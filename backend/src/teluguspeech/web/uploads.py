"""Upload handling: streaming size enforcement, sniffing, FFmpeg transcode."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from .config import FFMPEG_DURATION_GUARD_S, FFMPEG_TIMEOUT_S
from .errors import DecodeFailed, TooLarge, TooLong, UnsupportedFormat
from .formats import (
    classify_upload,
    ffmpeg_available,
    probe_duration_s_async,
    probe_with_ffmpeg_async,
    probe_with_ffprobe_async,
    run_bounded_process,
)


async def _write_upload_bounded(upload, path: str, max_bytes: int) -> tuple[bytes, int]:
    head = bytearray()
    total = 0
    with Path(path).open("wb") as output:
        while True:
            chunk = await upload.read(64 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise TooLarge(f"file too large ({total} bytes); limit is {max_bytes} bytes")
            if len(head) < 512:
                head.extend(chunk[: 512 - len(head)])
            output.write(chunk)
    return bytes(head), total


def _cleanup(*paths: str | Path) -> None:
    """Best-effort removal of temporary files."""
    for p in paths:
        Path(p).unlink(missing_ok=True)


async def materialise_upload(
    upload, max_bytes: int, max_duration_s: float
) -> tuple[str, str]:
    """Return (tmp_path, original_filename). Caller cleans tmp_path.

    ``max_duration_s`` comes from the shared web config and is enforced both
    here (early FFprobe rejection and a bounded FFmpeg decode) and again in the
    service layer after decoding. Over-limit audio is always rejected, never
    silently clipped.
    """
    filename = upload.filename or "upload"
    # Do not trust the client-supplied filename extension; use a neutral suffix.
    # Container detection relies on magic bytes (see formats.sniff_container).
    fd, tmp_path = tempfile.mkstemp(suffix=".bin")
    out_path = None
    try:
        os.close(fd)
        head, total = await _write_upload_bounded(upload, tmp_path, max_bytes)
        if total == 0:
            raise DecodeFailed("uploaded file is empty")
        _route, direct = classify_upload(head)

        # Early rejection from metadata avoids decoding obviously long audio.
        probed = await probe_duration_s_async(tmp_path)
        if probed is not None and probed > max_duration_s:
            raise TooLong(
                f"audio duration {probed:.1f}s exceeds {max_duration_s:.0f}s limit"
            )

        if direct:
            return tmp_path, filename

        if not ffmpeg_available():
            raise UnsupportedFormat(
                "this container/codec requires FFmpeg, which is not available"
            )
        meta_ok = await probe_with_ffprobe_async(tmp_path)
        if meta_ok is False:
            raise UnsupportedFormat("ffprobe could not read this file")
        if meta_ok is None and not await probe_with_ffmpeg_async(tmp_path):
            raise UnsupportedFormat("FFmpeg could not read this file")

        out_fd, out_path = tempfile.mkstemp(suffix=".wav")
        os.close(out_fd)
        Path(out_path).unlink(missing_ok=True)
        decode_cap = max_duration_s + FFMPEG_DURATION_GUARD_S
        try:
            result = await run_bounded_process(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-y",
                    "-protocol_whitelist", "file", "-i", tmp_path,
                    "-vn", "-ac", "1", "-ar", "16000", "-t", f"{decode_cap:.3f}",
                    "-f", "wav", out_path,
                ],
                FFMPEG_TIMEOUT_S,
            )
        except OSError as exc:
            raise DecodeFailed(f"FFmpeg transcode failed: {exc}") from exc
        if result is None:
            raise DecodeFailed("FFmpeg transcode timed out")
        returncode, _stdout, stderr = result
        if returncode != 0:
            err = stderr.decode("utf-8", "replace")[:200]
            raise DecodeFailed(f"FFmpeg transcode failed: {err}")
        _cleanup(tmp_path)
        return out_path, filename
    except BaseException:
        _cleanup(tmp_path)
        if out_path is not None:
            _cleanup(out_path)
        raise
