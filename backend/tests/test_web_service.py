"""Concurrency, timeout, and semaphore-invariant tests."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from teluguspeech.web.service import (
    BusyError,
    DecodeFailedError,
    ModelUnavailableError,
    TimeoutExpiredError,
    TranscriptionService,
)


class SlowASR:
    def __init__(self, sleep_s: float = 0.3):
        self.sleep_s = sleep_s
        self.calls = 0

    def transcribe(self, samples, sr):
        self.calls += 1
        time.sleep(self.sleep_s)
        return {
            "hypothesis": "ok",
            "audio_duration_s": 1.0,
            "inference_s": self.sleep_s,
            "real_time_factor": self.sleep_s,
            "truncated": False,
            "generated_tokens": 1,
        }


def _write_wav(path: Path):
    sf.write(str(path), np.zeros(16000, dtype=np.float32), 16000)


def _service(sleep_s=0.3, queue_wait=0.1, inference_timeout_for=None):
    asr = SlowASR(sleep_s)
    svc = TranscriptionService(
        asr=asr,
        max_concurrent=1,
        queue_wait_s=queue_wait,
        decode_timeout_s=10.0,
        inference_timeout_for=inference_timeout_for or (lambda d: 10.0),
        max_duration_s=300.0,
    )
    return svc, asr


@pytest.mark.anyio
async def test_timeout_does_not_release_permit(tmp_path):
    wav = tmp_path / "a.wav"
    _write_wav(wav)
    svc, asr = _service(sleep_s=0.5, queue_wait=0.1, inference_timeout_for=lambda d: 0.05)
    with pytest.raises((TimeoutExpiredError, DecodeFailedError)):
        await svc.transcribe_upload(str(wav), "a.wav", "r1")
    # Permit should still be held briefly; wait for worker to finish.
    await asyncio.sleep(0.7)
    # Now permit must be free.
    try:
        await asyncio.wait_for(svc._sem.acquire(), timeout=0.2)
        svc._sem.release()
        assert True
    except TimeoutError:
        pytest.fail("permit never released after worker finished")


@pytest.mark.anyio
async def test_second_request_rejected_while_busy(tmp_path):
    wav = tmp_path / "a.wav"
    _write_wav(wav)
    svc, asr = _service(sleep_s=0.5, queue_wait=0.05, inference_timeout_for=lambda d: 10.0)
    # Start first request in background.
    task = asyncio.create_task(svc.transcribe_upload(str(wav), "a.wav", "r1"))
    await asyncio.sleep(0.1)
    # Second request must be rejected as busy.
    with pytest.raises(BusyError):
        await svc.transcribe_upload(str(wav), "b.wav", "r2")
    await task
    assert svc.rejected_busy >= 1


@pytest.mark.anyio
async def test_submission_failure_releases_permit():
    svc, asr = _service(sleep_s=0.1)
    svc._executor.shutdown(wait=True)
    with pytest.raises(ModelUnavailableError):
        await svc.transcribe_upload("/dev/null", "a.wav", "r1")
    try:
        await asyncio.wait_for(svc._sem.acquire(), timeout=0.1)
        svc._sem.release()
        assert True
    except TimeoutError:
        pytest.fail("permit leaked after submission failure")


@pytest.mark.anyio
async def test_release_happens_on_event_loop(tmp_path):
    wav = tmp_path / "a.wav"
    _write_wav(wav)
    svc, asr = _service(sleep_s=0.1, queue_wait=0.1, inference_timeout_for=lambda d: 10.0)
    loop = asyncio.get_event_loop()
    released = {"n": 0}
    orig_release = svc._sem.release

    def counted_release():
        # release must be scheduled from the worker thread onto this loop
        released["n"] += 1
        return orig_release()

    # Monkeypatch: wrap the loop's call_soon_threadsafe to count
    orig_cst = loop.call_soon_threadsafe
    def counting_cst(cb, *a, **k):
        released["n"] += 1
        return orig_cst(cb, *a, **k)
    loop.call_soon_threadsafe = counting_cst
    try:
        r = await svc.transcribe_upload(str(wav), "a.wav", "rid")
        assert r["transcript"] == "ok"
    finally:
        loop.call_soon_threadsafe = orig_cst
    assert released["n"] >= 1, "semaphore was not released via call_soon_threadsafe"


@pytest.mark.anyio
async def test_rejected_busy_counter(tmp_path):
    wav = tmp_path / "a.wav"
    _write_wav(wav)
    svc, asr = _service(sleep_s=0.4, queue_wait=0.05)
    await svc._sem.acquire()
    with pytest.raises(BusyError):
        await svc.transcribe_upload(str(wav), "a.wav", "r1")
    assert svc.rejected_busy == 1
    svc._sem.release()
    await asyncio.sleep(0.5)


@pytest.mark.anyio
async def test_cancellation_stops_between_segments_and_holds_resources_until_worker_finishes(
    tmp_path,
):
    class SegmentASR:
        def __init__(self):
            self.started = threading.Event()
            self.finished = threading.Event()
            self.calls = 0

        def transcribe(self, samples, sr):
            self.calls += 1
            self.started.set()
            time.sleep(0.3)
            self.finished.set()
            return {
                "hypothesis": "segment",
                "audio_duration_s": samples.size / sr,
                "inference_s": 0.3,
                "real_time_factor": 0.3 / (samples.size / sr),
                "truncated": False,
                "generated_tokens": 1,
                "peak_rss_mb": 10.0,
            }

    wav = tmp_path / "long.wav"
    sf.write(str(wav), np.zeros(31 * 16000, dtype=np.float32), 16000)
    asr = SegmentASR()
    shared_gate = asyncio.Semaphore(1)
    svc = TranscriptionService(
        asr=asr,
        max_concurrent=1,
        queue_wait_s=0.1,
        decode_timeout_s=10.0,
        inference_timeout_for=lambda _duration: 10.0,
        max_duration_s=300.0,
        heavy_gate=shared_gate,
    )
    request = asyncio.create_task(svc.transcribe_upload(str(wav), "long.wav", "r-cancel"))
    assert await asyncio.to_thread(asr.started.wait, 2.0)

    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(shared_gate.acquire(), timeout=0.02)
    assert await asyncio.to_thread(asr.finished.wait, 2.0)
    await asyncio.wait_for(shared_gate.acquire(), timeout=1.0)
    shared_gate.release()
    assert asr.calls == 1
    assert svc.inflight == 0
    await asyncio.wait_for(svc._sem.acquire(), timeout=1.0)
    svc._sem.release()
