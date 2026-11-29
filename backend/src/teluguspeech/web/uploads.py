"""Upload handling: streaming size enforcement, sniffing, FFmpeg transcode."""

from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile
from pathlib import Path

from .config import FFMPEG_DURATION_GUARD_S, FFMPEG_TIMEOUT_S
from .errors import DecodeFailed, TooLarge, TooLong, UnsupportedFormat
from .formats import (
    classify_upload,
    ffmpeg_available,
    probe_duration_s,
    probe_with_ffmpeg,
    probe_with_ffprobe,
)


async def read_upload_bounded(upload, max_bytes: int) -> bytes:
    chunks = []
    total = 0
    while True:
        chunk = await upload.read(64 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise TooLarge(f"file too large ({total} bytes); limit is {max_bytes} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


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
    data = await read_upload_bounded(upload, max_bytes)
    if not data:
        raise DecodeFailed("uploaded file is empty")
    filename = upload.filename or "upload"
    # Do not trust the client-supplied filename extension; use a neutral suffix.
    # Container detection relies on magic bytes (see formats.sniff_container).
    suffix = ".bin"
    head = data[:512]

    _route, direct = classify_upload(head)

    fd, tmp_path = tempfile.mkstemp(suffix=suffix or ".bin")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
    except Exception:
        _cleanup(tmp_path)
        raise

    # Early rejection from container metadata where reliable. This avoids a
    # costly decode for obviously over-limit uploads. When metadata is missing
    # or inaccurate, the bounded decode below plus the service check still
    # detect the over-limit condition.
    probed = probe_duration_s(tmp_path)
    if probed is not None and probed > max_duration_s:
        _cleanup(tmp_path)
        raise TooLong(
            f"audio duration {probed:.1f}s exceeds {max_duration_s:.0f}s limit"
        )

    if direct:
        return tmp_path, filename

    # --- transcode path (M4A/MP4/Opus/unknown containers) ---
    if not ffmpeg_available():
        _cleanup(tmp_path)
        raise UnsupportedFormat(
            "this container/codec requires FFmpeg, which is not available"
        )
    meta_ok = probe_with_ffprobe(tmp_path)
    if meta_ok is False:
        _cleanup(tmp_path)
        raise UnsupportedFormat("ffprobe could not read this file")
    if meta_ok is None and not probe_with_ffmpeg(tmp_path):
        _cleanup(tmp_path)
        raise UnsupportedFormat("FFmpeg could not read this file")

    out_fd, out_path = tempfile.mkstemp(suffix=".wav")
    os.close(out_fd)
    Path(out_path).unlink(missing_ok=True)
    # Decode slightly past the limit, never past it without bound. The guard
    # guarantees an over-limit recording produces audio longer than the limit
    # so the service layer can reject it instead of returning a clipped prefix.
    decode_cap = max_duration_s + FFMPEG_DURATION_GUARD_S
    try:
        proc = await asyncio.to_thread(
            subprocess.run,
            [
                "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", tmp_path,
                "-vn", "-ac", "1", "-ar", "16000", "-t", f"{decode_cap:.3f}",
                "-f", "wav", out_path,
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=FFMPEG_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        _cleanup(tmp_path, out_path)
        raise DecodeFailed("FFmpeg transcode timed out") from exc
    except OSError as exc:
        _cleanup(tmp_path, out_path)
        raise DecodeFailed(f"FFmpeg transcode failed: {exc}") from exc
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", "replace")[:200]
        _cleanup(tmp_path, out_path)
        raise DecodeFailed(f"FFmpeg transcode failed: {err}")
    _cleanup(tmp_path)
    return out_path, filename
