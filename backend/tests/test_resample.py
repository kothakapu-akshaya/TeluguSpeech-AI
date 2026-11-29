"""Tests for the anti-aliased resampler and 16 kHz identity."""

from __future__ import annotations

import numpy as np
import pytest

from teluguspeech.audio import AudioError, resample, resample_linear


def test_identity_returns_copy():
    x = np.arange(100, dtype=np.float32) * 0.01
    y = resample(x, 16000, 16000)
    assert y.shape == x.shape
    assert y.dtype == np.float32
    assert np.array_equal(y, x)


def test_downsample_48k_to_16k_duration():
    x = np.zeros(48000, dtype=np.float32)
    x[24000] = 1.0
    y = resample(x, 48000, 16000)
    assert y.shape[0] == pytest.approx(16000, abs=1)


def test_downsample_suppresses_aliasing():
    # A 12 kHz tone in a 48 kHz signal is above the 16 kHz output Nyquist
    # (8 kHz) and must be removed, not aliased.
    t = np.arange(48000, dtype=np.float64) / 48000.0
    x = (0.5 * np.sin(2 * np.pi * 12000 * t)).astype(np.float32)
    y = resample(x, 48000, 16000)
    in_rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    out_rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    # Polyphase FIR (scipy-parity) leaves a small transition-band residual;
    # FFT brick-wall would be ~1e-12, but that is not the approved approach.
    assert out_rms / in_rms < 0.01


def test_dc_gain_preserved():
    x = np.full(8000, 0.25, dtype=np.float32)
    y = resample(x, 8000, 16000)
    # Polyphase FIR has interpolation ripple (scipy parity ~0.125 maxdev);
    # DC gain is checked via the mean, not pointwise.
    assert abs(float(y.mean()) - 0.25) < 1e-3


def test_impulse_peak_location():
    x = np.zeros(8000, dtype=np.float32)
    x[4000] = 1.0
    y = resample(x, 8000, 16000)
    assert y.shape[0] == pytest.approx(16000, abs=1)
    peak = int(np.argmax(np.abs(y)))
    assert abs(peak - 8000) <= 2


def test_upsample_8k_to_16k():
    x = np.zeros(8000, dtype=np.float32)
    x[4000] = 1.0
    y = resample(x, 8000, 16000)
    assert y.shape[0] == pytest.approx(16000, abs=1)


def test_44k_to_16k():
    x = np.zeros(44100, dtype=np.float32)
    x[22050] = 1.0
    y = resample(x, 44100, 16000)
    assert y.shape[0] == pytest.approx(16000, abs=2)


def test_bad_input_raises():
    with pytest.raises(AudioError):
        resample(np.zeros(10, dtype=np.float32), 0, 16000)
    with pytest.raises(AudioError):
        resample(np.zeros((2, 10), dtype=np.float32), 8000, 16000)
    with pytest.raises(AudioError):
        resample(np.zeros(0, dtype=np.float32), 8000, 16000)


def test_linear_still_works():
    out = resample_linear(np.full(100, 0.25, dtype=np.float32), 8000, 16000)
    assert out.shape == (200,)
    assert np.allclose(out, 0.25, atol=1e-6)


def test_empty_raises():
    with pytest.raises(AudioError):
        resample(np.zeros(0, dtype=np.float32), 8000, 16000)


def test_2d_raises():
    with pytest.raises(AudioError):
        resample(np.zeros((2, 10), dtype=np.float32), 8000, 16000)


def test_bad_sr_raises():
    with pytest.raises(AudioError):
        resample(np.zeros(10, dtype=np.float32), 0, 16000)
    with pytest.raises(AudioError):
        resample(np.zeros(10, dtype=np.float32), 8000, 0)


def test_very_short():
    for n in (1, 2, 3):
        x = np.full(n, 0.3, dtype=np.float32)
        y = resample(x, 8000, 16000)
        assert y.size >= 1
        assert np.all(np.isfinite(y))
        # First sample matches input (scipy parity); DC via mean is unreliable
        # for very short signals due to filter transients.
        assert abs(float(y[0]) - 0.3) < 1e-2


def test_odd_lengths():
    for n in (1001, 9999):
        x = np.random.RandomState(1).randn(n).astype(np.float32)
        y = resample(x, 48000, 16000)
        assert y.size == (n * 16000 + 48000 - 1) // 48000


def test_non_integer_ratio():
    for sr in (44100, 22050, 32000):
        x = np.random.RandomState(2).randn(sr).astype(np.float32)
        y = resample(x, sr, 16000)
        expected = (sr * 16000 + sr - 1) // sr
        assert y.size == expected


def test_ceiling_convention_divisible():
    # 48000 samples at 48k -> 16k: exactly 16000
    x = np.zeros(48000, dtype=np.float32)
    y = resample(x, 48000, 16000)
    assert y.size == 16000


def test_ceiling_convention_non_divisible():
    # 1000 samples at 48k -> 16k: ceil(1000/3)=334
    x = np.zeros(1000, dtype=np.float32)
    y = resample(x, 48000, 16000)
    assert y.size == (1000 * 16000 + 48000 - 1) // 48000


def test_matches_scipy():
    sp = pytest.importorskip("scipy.signal")

    rng = np.random.RandomState(0)
    x = rng.randn(48000).astype(np.float32)
    a = resample(x, 48000, 16000)
    b = sp.resample_poly(x, 16000, 48000)
    assert a.size == b.size
    assert np.allclose(a, b, atol=1e-5)


def test_boundary_no_extreme_ringing():
    a = np.zeros(16000, dtype=np.float32)
    a[8000:] = 1.0
    b = resample(a, 16000, 8000)
    # Polyphase transient trim keeps overshoot bounded (scipy parity ~1.07).
    assert float(b.max()) < 1.2
    assert float(b.min()) > -0.2
