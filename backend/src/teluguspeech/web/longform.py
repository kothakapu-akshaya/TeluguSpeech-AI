"""Sequential chunk-based transcription for the web application path only.

The shared ``BaselineASR.transcribe`` (used by the evaluation CLI) is kept
bit-for-bit unchanged. This module orchestrates that same loaded model over
contiguous segments so the whole accepted recording is transcribed. Whisper's
feature extractor truncates inputs to 3000 mel frames (30 s at 16 kHz), so
audio longer than that window would otherwise have its tail silently dropped.

Segmentation is non-overlapping and contiguous: every input sample belongs to
exactly one segment, so no audio is discarded and no overlapping text is
duplicated. A word straddling a boundary can be split; that is documented and
not "fixed" by lexical rewriting, which would be unvalidated.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from teluguspeech.inference import WHISPER_INPUT_WINDOW_SECONDS

CHUNK_WINDOW_S = WHISPER_INPUT_WINDOW_SECONDS
"""Verified Whisper input window (3000 mel frames at 16 kHz)."""


class LongformError(RuntimeError):
    """Raised when sequential transcription cannot complete."""


def transcribe_longform(
    asr: Any,
    samples: np.ndarray,
    sample_rate: int,
    *,
    target_sample_rate: int = 16000,
    stop_check: Callable[[], bool] | None = None,
    chunk_window_s: float = CHUNK_WINDOW_S,
) -> dict[str, Any]:
    """Transcribe ``samples`` completely, sequentially, using one loaded model.

    Short recordings take the original single-call path unchanged. Long ones
    are split into contiguous <=30 s segments, transcribed in chronological
    order, then joined with a single space. Any segment failure aborts the
    whole run; no partial transcript is returned as success.
    """
    if sample_rate != target_sample_rate:
        raise LongformError(
            f"expected {target_sample_rate} Hz audio, got {sample_rate} Hz"
        )
    if samples.ndim != 1 or samples.size == 0:
        raise LongformError(f"expected non-empty 1-D audio, got shape {samples.shape}")
    if chunk_window_s <= 0:
        raise LongformError("chunk window must be positive")

    total_samples = int(samples.size)
    duration_s = total_samples / float(sample_rate)
    chunk_samples = max(1, int(round(chunk_window_s * float(sample_rate))))

    # Preserve existing behavior exactly for audio inside one window. The only
    # addition is a uniform segment count used by the web response.
    if total_samples <= chunk_samples:
        result = asr.transcribe(samples, sample_rate)
        result.setdefault("segment_count", 1)
        return result

    segments: list[dict[str, Any]] = []
    start = 0
    while start < total_samples:
        # Cooperative cancellation / bounded runtime check between segments.
        if stop_check is not None and stop_check():
            raise LongformError("transcription stopped (cancelled or timed out)")
        end = min(start + chunk_samples, total_samples)
        # Contiguous slice: every sample is covered exactly once. Slicing is a
        # view/copy of the original buffer; no resampling or modification.
        chunk = samples[start:end]
        # Reuse the same model instance; never reload or run in parallel.
        result = asr.transcribe(chunk, sample_rate)
        segments.append(result)
        start = end

    # Chronological assembly; whitespace-only join, no lexical rewriting.
    texts = [str(segment["hypothesis"]).strip() for segment in segments]
    hypothesis = " ".join(text for text in texts if text)

    total_inference_s = sum(float(segment["inference_s"]) for segment in segments)
    return {
        "hypothesis": hypothesis,
        "generated_tokens": sum(int(segment["generated_tokens"]) for segment in segments),
        "truncated": any(bool(segment["truncated"]) for segment in segments),
        "inference_s": round(total_inference_s, 3),
        "audio_duration_s": round(duration_s, 3),
        "real_time_factor": (
            round(total_inference_s / duration_s, 3) if duration_s > 0 else 0.0
        ),
        "peak_rss_mb": max(float(segment["peak_rss_mb"]) for segment in segments),
        "segment_count": len(segments),
    }
