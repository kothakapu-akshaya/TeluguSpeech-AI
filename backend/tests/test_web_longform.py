"""Regression tests for sequential long-audio transcription (web path only)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from teluguspeech.web.longform import LongformError, transcribe_longform
from teluguspeech.web.service import (
    InferenceFailedError,
    TooLongError,
    TranscriptionService,
)

SR = 16000
WINDOW_SAMPLES = 30 * SR


class MockASR:
    """Records segment boundaries without touching a real model."""

    def __init__(self, fail_at: int | None = None, truncated_at: set[int] | None = None):
        self.inference_cfg = SimpleNamespace(target_sample_rate=SR)
        self.calls: list[dict] = []
        self.load_count = 0
        self.fail_at = fail_at
        self.truncated_at = truncated_at or set()

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> dict:
        idx = len(self.calls)
        if self.fail_at == idx:
            raise RuntimeError("segment failed")
        self.calls.append({
            "index": idx,
            "size": int(samples.size),
            "first": int(samples[0]),
            "last": int(samples[-1]),
        })
        text = f"seg{idx}"
        dur = samples.size / float(sample_rate)
        return {
            "hypothesis": f"  {text}  ",
            "generated_tokens": 10,
            "truncated": idx in self.truncated_at,
            "inference_s": 0.5,
            "audio_duration_s": round(dur, 3),
            "real_time_factor": 0.5 / dur,
            "peak_rss_mb": 100.0,
        }


def _samples(seconds: float) -> np.ndarray:
    # Integer sample values let boundary tests verify exact coverage indices.
    return np.arange(int(seconds * SR), dtype=np.float32)


def test_short_audio_uses_single_call_and_preserves_result():
    asr = MockASR()
    samples = _samples(5)
    direct = asr.transcribe(samples, SR)
    asr.calls.clear()
    result = transcribe_longform(asr, samples, SR)
    assert len(asr.calls) == 1
    assert result["hypothesis"] == direct["hypothesis"]
    assert result["segment_count"] == 1
    assert result["inference_s"] == direct["inference_s"]


def test_exactly_thirty_seconds_stays_single_segment():
    asr = MockASR()
    result = transcribe_longform(asr, _samples(30), SR)
    assert len(asr.calls) == 1
    assert asr.calls[0]["size"] == WINDOW_SAMPLES
    assert result["segment_count"] == 1


def test_just_beyond_thirty_seconds_uses_two_segments():
    asr = MockASR()
    result = transcribe_longform(asr, _samples(30.1), SR)
    assert len(asr.calls) == 2
    assert result["segment_count"] == 2


def test_multiple_segments_and_final_partial_segment():
    asr = MockASR()
    result = transcribe_longform(asr, _samples(65), SR)
    assert [c["size"] for c in asr.calls] == [WINDOW_SAMPLES, WINDOW_SAMPLES, 5 * SR]
    assert result["segment_count"] == 3
    assert result["hypothesis"] == "seg0 seg1 seg2"


def test_exactly_300_seconds_uses_ten_segments():
    asr = MockASR()
    result = transcribe_longform(asr, _samples(300), SR)
    assert len(asr.calls) == 10
    assert all(c["size"] == WINDOW_SAMPLES for c in asr.calls)
    assert result["segment_count"] == 10


def test_complete_sample_coverage_without_gaps_or_overlap():
    total = int(95 * SR)
    asr = MockASR()
    transcribe_longform(asr, _samples(95), SR)
    expected_start = 0
    for call in asr.calls:
        assert call["first"] == expected_start
        expected_end = expected_start + call["size"] - 1
        assert call["last"] == expected_end
        expected_start = expected_end + 1
    assert expected_start == total


def test_single_model_instance_reused_no_reload():
    asr = MockASR()
    transcribe_longform(asr, _samples(95), SR)
    assert asr.load_count == 0
    assert len(asr.calls) == 4  # same object handled every segment


def test_truncation_propagates_from_any_segment():
    asr = MockASR(truncated_at={2})
    result = transcribe_longform(asr, _samples(95), SR)
    assert result["truncated"] is True


def test_failure_in_later_segment_aborts_without_partial_transcript():
    asr = MockASR(fail_at=2)
    with pytest.raises(RuntimeError, match="segment failed"):
        transcribe_longform(asr, _samples(95), SR)
    assert len(asr.calls) == 2


def test_cancellation_between_segments():
    state = {"n": 0}

    def stop_check() -> bool:
        state["n"] += 1
        return state["n"] >= 2  # stop before the 2nd segment

    asr = MockASR()
    with pytest.raises(LongformError, match="stopped"):
        transcribe_longform(asr, _samples(95), SR, stop_check=stop_check)
    assert len(asr.calls) == 1


def test_aggregate_duration_and_rtf_cover_whole_recording():
    asr = MockASR()
    result = transcribe_longform(asr, _samples(65), SR)
    assert result["audio_duration_s"] == pytest.approx(65.0, abs=0.01)
    assert result["inference_s"] == pytest.approx(1.5)
    assert result["real_time_factor"] == pytest.approx(1.5 / 65.0, abs=0.001)
    assert result["generated_tokens"] == 30


@pytest.mark.anyio
async def test_service_combines_long_audio_and_preserves_normalization(tmp_path):
    wav = tmp_path / "long.wav"
    sf.write(str(wav), np.zeros(31 * SR, dtype=np.float32), SR)
    asr = MockASR()
    svc = TranscriptionService(
        asr=asr,
        max_concurrent=1,
        queue_wait_s=0.1,
        decode_timeout_s=10.0,
        inference_timeout_for=lambda d: 60.0,
        max_duration_s=300.0,
    )
    result = await svc.transcribe_upload(str(wav), "long.wav", "r1")
    # Each segment hypothesis is stripped and joined with a single space.
    assert result["transcript"] == "seg0 seg1"
    assert result["normalized_transcript"] == "seg0 seg1"
    assert result["segment_count"] == 2
    assert result["audio_duration_s"] == pytest.approx(31.0, abs=0.01)


@pytest.mark.anyio
async def test_service_rejects_over_limit_before_longform(tmp_path):
    wav = tmp_path / "over.wav"
    sf.write(str(wav), np.zeros(301 * SR, dtype=np.float32), SR)
    asr = MockASR()
    svc = TranscriptionService(
        asr=asr,
        max_concurrent=1,
        queue_wait_s=0.1,
        decode_timeout_s=30.0,
        inference_timeout_for=lambda d: 60.0,
        max_duration_s=300.0,
    )
    with pytest.raises(TooLongError):
        await svc.transcribe_upload(str(wav), "over.wav", "r1")
    assert asr.calls == []


@pytest.mark.anyio
async def test_service_timeout_stops_between_segments(tmp_path):
    wav = tmp_path / "long.wav"
    sf.write(str(wav), np.zeros(31 * SR, dtype=np.float32), SR)
    asr = MockASR()
    svc = TranscriptionService(
        asr=asr,
        max_concurrent=1,
        queue_wait_s=0.1,
        decode_timeout_s=10.0,
        inference_timeout_for=lambda d: -1.0,  # deadline already expired
        max_duration_s=300.0,
    )
    with pytest.raises(InferenceFailedError):
        await svc.transcribe_upload(str(wav), "long.wav", "r1")
    assert len(asr.calls) <= 2
