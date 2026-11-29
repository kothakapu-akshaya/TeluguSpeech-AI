"""Regression tests for duration-limit enforcement and formatting normalization.

Covers the FFmpeg silent-clipping fix and the web formatting-normalization
integration without requiring a real model or network access.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from teluguspeech.web import uploads
from teluguspeech.web.errors import DecodeFailed, TooLong
from teluguspeech.web.routes import _err_map
from teluguspeech.web.service import TooLongError, TranscriptionService


class FakeUpload:
    def __init__(self, data: bytes, filename: str = "a.bin"):
        self._data = data
        self.filename = filename

    async def read(self, n: int) -> bytes:
        if not self._data:
            return b""
        chunk, self._data = self._data[:n], self._data[n:]
        return chunk


def _mkstemp_factory(tmp_path: Path, created: list[str]):
    def fake_mkstemp(suffix: str = ".bin"):
        p = tmp_path / f"f{len(created)}{suffix}"
        fd = os.open(str(p), os.O_CREAT | os.O_WRONLY, 0o600)
        created.append(str(p))
        return fd, str(p)

    return fake_mkstemp


def _async_result(value):
    async def result(*_args, **_kwargs):
        return value

    return result


def test_error_map_exposes_too_long_code():
    mapping = _err_map()
    assert mapping[TooLong] == ("TOO_LONG", 400)
    assert mapping[TooLongError] == ("TOO_LONG", 400)


@pytest.mark.anyio
@pytest.mark.parametrize("direct", [True, False])
async def test_duration_under_limit_is_accepted(monkeypatch, tmp_path, direct):
    created: list[str] = []
    monkeypatch.setattr(uploads.tempfile, "mkstemp", _mkstemp_factory(tmp_path, created))
    monkeypatch.setattr(uploads, "classify_upload", lambda head: ("route", direct))
    monkeypatch.setattr(uploads, "probe_duration_s_async", _async_result(5.0))
    monkeypatch.setattr(uploads, "ffmpeg_available", lambda: True)
    monkeypatch.setattr(uploads, "probe_with_ffprobe_async", _async_result(True))

    async def fake_run(cmd, timeout):
        out = cmd[-1]
        sf.write(out, np.zeros(16000, dtype=np.float32), 16000)
        return 0, b"", b""

    monkeypatch.setattr(uploads, "run_bounded_process", fake_run)

    path, _ = await uploads.materialise_upload(FakeUpload(b"x" * 10), 1000, 300.0)
    assert Path(path).is_file()
    assert created, "expected a temporary file"


@pytest.mark.anyio
async def test_duration_exactly_at_limit_is_accepted(monkeypatch, tmp_path):
    created: list[str] = []
    monkeypatch.setattr(uploads.tempfile, "mkstemp", _mkstemp_factory(tmp_path, created))
    monkeypatch.setattr(uploads, "classify_upload", lambda head: ("wav", True))
    monkeypatch.setattr(uploads, "probe_duration_s_async", _async_result(300.0))

    path, _ = await uploads.materialise_upload(FakeUpload(b"x" * 10), 1000, 300.0)
    assert Path(path).is_file()


@pytest.mark.anyio
@pytest.mark.parametrize("direct", [True, False])
async def test_duration_over_limit_is_rejected_even_for_transcode(
    monkeypatch, tmp_path, direct
):
    created: list[str] = []
    monkeypatch.setattr(uploads.tempfile, "mkstemp", _mkstemp_factory(tmp_path, created))
    monkeypatch.setattr(uploads, "classify_upload", lambda head: ("route", direct))
    monkeypatch.setattr(uploads, "probe_duration_s_async", _async_result(301.0))

    with pytest.raises(TooLong):
        await uploads.materialise_upload(FakeUpload(b"x" * 10), 1000, 300.0)
    assert all(not Path(p).exists() for p in created), "temporary files leaked"


@pytest.mark.anyio
async def test_missing_ffprobe_duration_uses_bounded_decode_cap(monkeypatch, tmp_path):
    created: list[str] = []
    monkeypatch.setattr(uploads.tempfile, "mkstemp", _mkstemp_factory(tmp_path, created))
    monkeypatch.setattr(uploads, "classify_upload", lambda head: ("mp4", False))
    monkeypatch.setattr(uploads, "probe_duration_s_async", _async_result(None))
    monkeypatch.setattr(uploads, "ffmpeg_available", lambda: True)
    monkeypatch.setattr(uploads, "probe_with_ffprobe_async", _async_result(True))
    seen: dict = {}

    async def fake_run(cmd, timeout):
        seen["cmd"] = cmd
        out = cmd[-1]
        sf.write(out, np.zeros(16000, dtype=np.float32), 16000)
        return 0, b"", b""

    monkeypatch.setattr(uploads, "run_bounded_process", fake_run)
    await uploads.materialise_upload(FakeUpload(b"x" * 10), 1000, 300.0)
    assert "301.000" in seen["cmd"], "FFmpeg must decode slightly past the limit"
    assert "-t" in seen["cmd"]


@pytest.mark.anyio
async def test_ffmpeg_timeout_cleans_up(monkeypatch, tmp_path):
    created: list[str] = []
    monkeypatch.setattr(uploads.tempfile, "mkstemp", _mkstemp_factory(tmp_path, created))
    monkeypatch.setattr(uploads, "classify_upload", lambda head: ("mp4", False))
    monkeypatch.setattr(uploads, "probe_duration_s_async", _async_result(None))
    monkeypatch.setattr(uploads, "ffmpeg_available", lambda: True)
    monkeypatch.setattr(uploads, "probe_with_ffprobe_async", _async_result(True))

    async def timeout(*args, **kwargs):
        return None

    monkeypatch.setattr(uploads, "run_bounded_process", timeout)
    with pytest.raises(DecodeFailed):
        await uploads.materialise_upload(FakeUpload(b"x" * 10), 1000, 300.0)
    assert all(not Path(p).exists() for p in created), "temporary files leaked"


@pytest.mark.anyio
async def test_ffmpeg_failure_cleans_up(monkeypatch, tmp_path):
    created: list[str] = []
    monkeypatch.setattr(uploads.tempfile, "mkstemp", _mkstemp_factory(tmp_path, created))
    monkeypatch.setattr(uploads, "classify_upload", lambda head: ("mp4", False))
    monkeypatch.setattr(uploads, "probe_duration_s_async", _async_result(None))
    monkeypatch.setattr(uploads, "ffmpeg_available", lambda: True)
    monkeypatch.setattr(uploads, "probe_with_ffprobe_async", _async_result(True))
    monkeypatch.setattr(
        uploads, "run_bounded_process", _async_result((1, b"", b"bad"))
    )
    with pytest.raises(DecodeFailed):
        await uploads.materialise_upload(FakeUpload(b"x" * 10), 1000, 300.0)
    assert all(not Path(p).exists() for p in created), "temporary files leaked"


@pytest.mark.anyio
async def test_cancellation_during_probe_cleans_temporary_upload(monkeypatch, tmp_path):
    created: list[str] = []
    started = asyncio.Event()
    monkeypatch.setattr(uploads.tempfile, "mkstemp", _mkstemp_factory(tmp_path, created))
    monkeypatch.setattr(uploads, "classify_upload", lambda _head: ("wav", True))

    async def wait_for_probe(_path):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(uploads, "probe_duration_s_async", wait_for_probe)
    task = asyncio.create_task(
        uploads.materialise_upload(FakeUpload(b"RIFF\x00\x00\x00\x00WAVE"), 1000, 300.0)
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert all(not Path(path).exists() for path in created), "temporary files leaked"


class WhitespaceASR:
    def transcribe(self, samples, sr):
        return {
            "hypothesis": "  హలో   వాక్యం  ",
            "audio_duration_s": 1.0,
            "inference_s": 0.01,
            "real_time_factor": 0.01,
            "truncated": False,
            "generated_tokens": 2,
        }


@pytest.mark.anyio
async def test_web_preserves_original_and_adds_normalized_transcript(tmp_path):
    wav = tmp_path / "a.wav"
    sf.write(str(wav), np.zeros(16000, dtype=np.float32), 16000)
    svc = TranscriptionService(
        asr=WhitespaceASR(),
        max_concurrent=1,
        queue_wait_s=0.1,
        decode_timeout_s=10.0,
        inference_timeout_for=lambda d: 10.0,
        max_duration_s=300.0,
    )
    result = await svc.transcribe_upload(str(wav), "a.wav", "r1")
    assert result["transcript"] == "  హలో   వాక్యం  "
    assert result["normalized_transcript"] == "హలో వాక్యం"


@pytest.mark.anyio
async def test_service_rejects_audio_over_configured_limit(tmp_path):
    # 301 seconds at 16 kHz: detected after decode even when metadata is absent.
    wav = tmp_path / "long.wav"
    sf.write(str(wav), np.zeros(301 * 16000, dtype=np.float32), 16000)
    svc = TranscriptionService(
        asr=WhitespaceASR(),
        max_concurrent=1,
        queue_wait_s=0.1,
        decode_timeout_s=30.0,
        inference_timeout_for=lambda d: 60.0,
        max_duration_s=300.0,
    )
    with pytest.raises(TooLongError):
        await svc.transcribe_upload(str(wav), "long.wav", "r1")
