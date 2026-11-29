"""Audio loading with explicit sample-rate and channel handling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


class AudioError(ValueError):
    """Raised when an audio file is missing, empty, or undecodable."""


@dataclass(frozen=True)
class AudioData:
    samples: np.ndarray
    sample_rate: int
    original_sample_rate: int
    original_channels: int
    duration_s: float
    resampled: bool


def resample_linear(x: np.ndarray, original_sr: int, target_sr: int) -> np.ndarray:
    """Linear-interpolation resampling (legacy, no anti-aliasing).

    Retained for backwards compatibility and tests. ``load_audio`` uses the
    anti-aliased :func:`resample` instead.
    """
    if original_sr <= 0 or target_sr <= 0:
        raise AudioError("sample rates must be positive")
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1:
        raise AudioError(f"expected 1-D audio, got shape {x.shape}")
    if x.size == 0:
        raise AudioError("cannot resample empty audio")
    if original_sr == target_sr:
        return x

    n_out = max(1, int(round(x.size * target_sr / original_sr)))
    source_positions = np.arange(x.size, dtype=np.float64)
    target_positions = np.arange(n_out, dtype=np.float64) * (original_sr / target_sr)
    return np.interp(target_positions, source_positions, x).astype(np.float32)


def _firwin_lowpass(num_taps: int, cutoff_norm: float) -> np.ndarray:
    """Kaiser-windowed sinc low-pass FIR (cutoff_norm in (0, 1] vs Nyquist)."""
    if num_taps < 1:
        return np.zeros(0, dtype=np.float64)
    if num_taps == 1:
        return np.ones(1, dtype=np.float64)
    n = np.arange(num_taps, dtype=np.float64) - (num_taps - 1) / 2.0
    # sinc with cutoff_norm: h = cutoff_norm * sinc(cutoff_norm * n)
    with np.errstate(divide="ignore", invalid="ignore"):
        sinc = np.where(n == 0, 1.0, np.sin(np.pi * cutoff_norm * n) / (np.pi * cutoff_norm * n))
    h = cutoff_norm * sinc
    w = np.kaiser(num_taps, 5.0)
    h = h * w
    s = h.sum()
    if s != 0:
        h = h / s
    return h


def resample(x: np.ndarray, original_sr: int, target_sr: int) -> np.ndarray:
    """Anti-aliased resampling via a NumPy-only polyphase FIR filter.

    Mirrors the ``scipy.signal.resample_poly`` approach (FIR low-pass at
    ``1 / max(up, down)`` normalised to Nyquist, Kaiser window beta=5.0,
    half-length ``10 * max(up, down)``) without adding a SciPy dependency.
    Boundary handling uses zero padding plus a leading-transient trim, which
    keeps ringing bounded at the edges.

    Output length uses the ceiling convention:
        n_out = ceil(n_in * target_sr / original_sr)

    16 kHz input is returned as an exact copy (see ``load_audio``), so the
    pinned baseline path is byte-identical.
    """
    if original_sr <= 0 or target_sr <= 0:
        raise AudioError("sample rates must be positive")
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1:
        raise AudioError(f"expected 1-D audio, got shape {x.shape}")
    if x.size == 0:
        raise AudioError("cannot resample empty audio")
    if original_sr == target_sr:
        return x.copy()

    n_in = int(x.size)
    up = int(target_sr)
    down = int(original_sr)
    g = math.gcd(up, down)
    up //= g
    down //= g
    if up == 1 and down == 1:
        return x.copy()

    max_rate = max(up, down)
    half_len = 10 * max_rate
    num_taps = 2 * half_len + 1
    cutoff_norm = 1.0 / max_rate
    h = _firwin_lowpass(num_taps, cutoff_norm)
    h = h * up

    n_out = (n_in * target_sr + original_sr - 1) // original_sr
    if n_out < 1:
        n_out = 1

    # Padding / trim parameters (scipy resample_poly convention).
    n_pre_pad = down - (half_len % down)
    if n_pre_pad == down:
        n_pre_pad = 0
    n_pre_remove = (half_len + n_pre_pad) // down
    n_post_pad = half_len // up + 2

    padded = np.pad(x.astype(np.float64), (n_pre_pad, n_post_pad), mode="constant")

    n_padded = padded.size
    # Polyphase filtering: compute outputs for upfirdn indices
    # [n_pre_remove, n_pre_remove + n_out).
    out = np.zeros(n_out, dtype=np.float64)
    # Pre-extract h as float64.
    hf = h.astype(np.float64)
    for idx in range(n_out):
        i = idx + n_pre_remove  # upfirdn output index over padded signal
        p = (i * down) % up
        q = (i * down) // up  # base input index in padded coords
        coeffs = hf[p::up]  # sub-filter for this phase
        m = coeffs.size
        # accumulate coeffs[t] * padded[q - t]
        acc = 0.0
        # t from 0..m-1
        for t in range(m):
            src = q - t
            if 0 <= src < n_padded:
                acc += float(coeffs[t]) * float(padded[src])
        out[idx] = acc

    return out.astype(np.float32)


def load_audio(path: str | Path, target_sr: int = 16000) -> AudioData:
    """Load ``path`` as mono float32 at ``target_sr``.

    Multi-channel input is downmixed by averaging channels. The original
    channel count and sample rate are reported so that conversions are visible
    in prediction records.
    """
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"audio file not found: {path}")

    try:
        info = sf.info(str(path))
    except Exception as exc:  # soundfile raises various libsndfile errors
        raise AudioError(f"cannot read audio metadata for {path}: {exc}") from exc

    if info.frames <= 0:
        raise AudioError(f"audio file has no frames: {path}")

    try:
        samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:
        raise AudioError(f"cannot decode audio {path}: {exc}") from exc

    if samples.size == 0:
        raise AudioError(f"audio file decoded to zero samples: {path}")

    channels = int(samples.shape[1])
    mono = samples.mean(axis=1, dtype=np.float32).astype(np.float32, copy=False)
    if not np.isfinite(mono).all():
        raise AudioError(f"audio contains non-finite samples: {path}")

    original_sr = int(sample_rate)
    duration = float(info.frames) / float(original_sr)
    resampled = original_sr != target_sr
    if resampled:
        mono = resample(mono, original_sr, target_sr)

    return AudioData(
        samples=mono,
        sample_rate=int(target_sr),
        original_sample_rate=original_sr,
        original_channels=channels,
        duration_s=duration,
        resampled=resampled,
    )
