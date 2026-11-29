"""Format sniffing and OGG codec identification tests."""

from __future__ import annotations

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
