"""Format sniffing and OGG codec identification tests."""

from __future__ import annotations

import asyncio
import sys

import pytest

from teluguspeech.web.formats import (
    classify_upload,
    ogg_codec,
    sniff_container,
)


def test_sniff_wav():
    head = b"RIFF\x00\x00\x00\x00WAVEfmt "
    assert sniff_container(head) == "wav"


def test_sniff_flac():
    assert sniff_container(b"fLaC\x00\x00\x00\x00") == "flac"


def test_sniff_ogg():
    assert sniff_container(b"OggS\x00\x02" + b"\x00" * 10) == "ogg"


def test_sniff_mp3_id3():
    assert sniff_container(b"ID3\x04\x00\x00" + b"\x00" * 10) == "mp3"


def test_sniff_mp4():
    head = b"\x00\x00\x00\x18ftypM4A " + b"\x00" * 10
    assert sniff_container(head) == "mp4"


def test_ogg_vorbis_codec():
    head = b"OggS" + b"\x00" * 20 + b"\x01vorbis" + b"\x00" * 10
    assert ogg_codec(head) == "vorbis"


def test_ogg_opus_codec():
    head = b"OggS" + b"\x00" * 20 + b"OpusHead" + b"\x00" * 10
    assert ogg_codec(head) == "opus"


def test_classify_vorbis_direct():
    head = b"OggS" + b"\x00" * 20 + b"\x01vorbis"
    route, direct = classify_upload(head)
    assert direct is True


def test_classify_opus_transcode():
    head = b"OggS" + b"\x00" * 20 + b"OpusHead"
    route, direct = classify_upload(head)
    assert direct is False


def test_classify_unknown():
    route, direct = classify_upload(b"\x00\x00\x00\x00garbage")
    assert direct is False


def test_ffprobe_available_returns_bool():
    from teluguspeech.web.formats import ffprobe_available

    assert isinstance(ffprobe_available(), bool)


def test_probe_with_ffprobe_returns_none_when_missing(monkeypatch):
    from teluguspeech.web import formats

    monkeypatch.setattr(formats, "ffprobe_available", lambda: False)
    assert formats.probe_with_ffprobe("/tmp/nope.bin") is None


@pytest.mark.anyio
async def test_async_probes_restrict_input_protocols(monkeypatch):
    from teluguspeech.web import formats

    commands = []

    async def fake_run(args, timeout_s):
        commands.append(list(args))
        if "-show_entries" in args:
            return 0, b"12.5\n", b""
        if args[0] == "ffprobe":
            return 0, b'{"format":{"format_name":"wav"}}', b""
        return 0, b"", b""

    monkeypatch.setattr(formats, "ffprobe_available", lambda: True)
    monkeypatch.setattr(formats, "ffmpeg_available", lambda: True)
    monkeypatch.setattr(formats, "run_bounded_process", fake_run)

    assert await formats.probe_duration_s_async("/tmp/audio.bin") == 12.5
    assert await formats.probe_with_ffprobe_async("/tmp/audio.bin") is True
    assert await formats.probe_with_ffmpeg_async("/tmp/audio.bin") is True
    assert all(
        command[command.index("-protocol_whitelist") + 1] == "file"
        for command in commands
    )


@pytest.mark.anyio
async def test_bounded_process_terminates_after_timeout():
    from teluguspeech.web.formats import run_bounded_process

    result = await run_bounded_process(
        [sys.executable, "-c", "import time; time.sleep(5)"], timeout_s=0.05
    )

    assert result is None


@pytest.mark.anyio
async def test_bounded_process_reaps_child_when_cancelled(monkeypatch):
    from teluguspeech.web import formats

    spawned = []
    create_process = asyncio.create_subprocess_exec

    async def capture_process(*args, **kwargs):
        process = await create_process(*args, **kwargs)
        spawned.append(process)
        return process

    monkeypatch.setattr(formats.asyncio, "create_subprocess_exec", capture_process)
    task = asyncio.create_task(
        formats.run_bounded_process(
            [sys.executable, "-c", "import time; time.sleep(5)"], timeout_s=10
        )
    )
    while not spawned:
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert spawned[0].returncode is not None
