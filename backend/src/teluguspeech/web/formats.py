"""Audio format detection and capability reporting."""

from __future__ import annotations

import asyncio
import contextlib
import json as _json
import math
import shutil
import subprocess
from collections.abc import Sequence

from .config import FFPROBE_TIMEOUT_S

# Soundfile-decodable containers (libsndfile 1.2.2).
SOUNDFILE_FORMATS = {"wav", "flac", "ogg", "mp3"}


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def ffprobe_available() -> bool:
    return shutil.which("ffprobe") is not None


async def run_bounded_process(
    args: Sequence[str], timeout_s: float
) -> tuple[int, bytes, bytes] | None:
    """Run a bounded subprocess without blocking the async request loop.

    Returns ``None`` on timeout. Cancellation terminates and reaps the child
    before propagating so callers can safely clean up its temporary files.
    """
    process = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    communication = asyncio.create_task(process.communicate())
    try:
        stdout, stderr = await asyncio.wait_for(
            asyncio.shield(communication), timeout=timeout_s
        )
    except TimeoutError:
        await _stop_process(process, communication)
        return None
    except asyncio.CancelledError:
        await _stop_process(process, communication)
        raise
    returncode = process.returncode
    if returncode is None:
        raise RuntimeError("subprocess communication completed before process exit")
    return returncode, stdout, stderr


async def _stop_process(
    process: asyncio.subprocess.Process,
    communication: asyncio.Task[tuple[bytes, bytes]],
) -> None:
    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=1.0)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
    await communication


async def probe_with_ffprobe_async(path: str) -> bool | None:
    """Asynchronously check whether FFprobe can parse a local file."""
    if not ffprobe_available():
        return None
    try:
        result = await run_bounded_process(
            [
                "ffprobe", "-v", "error", "-protocol_whitelist", "file",
                "-show_format", "-of", "json", path,
            ],
            15,
        )
    except OSError:
        return None
    if result is None:
        return None
    returncode, stdout, _stderr = result
    if returncode != 0:
        return False
    try:
        data = _json.loads(stdout.decode("utf-8", "replace") or "{}")
    except (ValueError, UnicodeDecodeError):
        return False
    return bool(data.get("format"))


async def probe_duration_s_async(path: str) -> float | None:
    """Asynchronously return container duration, or None when unreliable."""
    if not ffprobe_available():
        return None
    try:
        result = await run_bounded_process(
            [
                "ffprobe", "-v", "error", "-protocol_whitelist", "file",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                path,
            ],
            FFPROBE_TIMEOUT_S,
        )
    except OSError:
        return None
    if result is None:
        return None
    returncode, stdout, _stderr = result
    if returncode != 0:
        return None
    try:
        value = float(stdout.decode("utf-8", "replace").strip())
    except (ValueError, TypeError):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return value


async def probe_with_ffmpeg_async(path: str) -> bool:
    """Asynchronously perform a bounded decode probe on a local file."""
    if not ffmpeg_available():
        return False
    try:
        result = await run_bounded_process(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
                "-i", path, "-f", "null", "-",
            ],
            30,
        )
    except OSError:
        return False
    return result is not None and result[0] == 0


def probe_with_ffprobe(path: str) -> bool | None:
    """Metadata-only probe using ffprobe.

    Returns True/False when ffprobe is available, None when it is not (caller
    should fall back to a full ffmpeg decode probe).
    """
    if not ffprobe_available():
        return None
    try:
        r = subprocess.run(
            [
                "ffprobe", "-v", "error", "-protocol_whitelist", "file",
                "-show_format", "-of", "json", path,
            ],
            capture_output=True, timeout=15,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if r.returncode != 0:
        return False
    try:
        data = _json.loads((r.stdout or b"").decode("utf-8", "replace") or "{}")
    except (ValueError, UnicodeDecodeError):
        return False
    return bool(data.get("format"))


def probe_duration_s(path: str) -> float | None:
    """Return container duration in seconds, or None when unavailable.

    Uses FFprobe metadata only (no decoding). Returns None on missing/unreliable
    metadata so callers can fall back to bounded decoding. A value is only
    returned when it is finite and positive.
    """
    if not ffprobe_available():
        return None
    try:
        r = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-protocol_whitelist", "file",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                path,
            ],
            capture_output=True,
            timeout=FFPROBE_TIMEOUT_S,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if r.returncode != 0:
        return None
    try:
        value = float((r.stdout or b"").decode("utf-8", "replace").strip())
    except (ValueError, TypeError):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return value


def soundfile_formats() -> list[str]:
    try:
        import soundfile as sf

        fmts = sf.available_formats() or {}
        out = []
        for k, v in fmts.items():
            if v is not None:
                out.append(k.lower())
        return sorted(set(out))
    except Exception:  # noqa: BLE001
        return sorted(SOUNDFILE_FORMATS)


def sniff_container(head: bytes) -> str:
    """Return a coarse container label from magic bytes."""
    if len(head) < 4:
        return "unknown"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"fLaC":
        return "flac"
    if head[:4] == b"OggS":
        return "ogg"
    # MP3: ID3 tag or MPEG frame sync.
    if head[:3] == b"ID3":
        return "mp3"
    if len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0:
        return "mp3"
    # ISO base media file format (M4A/MP4/MOV).
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return "mp4"
    return "unknown"


def ogg_codec(head: bytes) -> str:
    """Identify the codec inside an Ogg container from its first packet."""
    # Vorbis identification header begins with 0x01 'vorbis'.
    if b"\x01vorbis" in head[:256]:
        return "vorbis"
    if b"OpusHead" in head[:256]:
        return "opus"
    if b"Speex" in head[:256] or b"Speex   " in head[:256]:
        return "speex"
    if b"\x7fFLAC" in head[:256]:
        return "flac"
    return "unknown"


def classify_upload(head: bytes) -> tuple[str, bool]:
    """Return (route, soundfile_direct) where route in {wav,flac,mp3,ogg-vorbis,transcode}."""
    container = sniff_container(head)
    if container == "wav":
        return "wav", True
    if container == "flac":
        return "flac", True
    if container == "mp3":
        return "mp3", True
    if container == "ogg":
        codec = ogg_codec(head)
        if codec == "vorbis":
            return "ogg-vorbis", True
        if codec == "flac":
            return "ogg-flac", True
        # opus / speex / unknown -> ffmpeg
        return f"ogg-{codec}", False
    if container == "mp4":
        return "mp4", False
    return "unknown", False


def probe_with_ffmpeg(path: str) -> bool:
    if not ffmpeg_available():
        return False
    try:
        r = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
                "-i", path, "-f", "null", "-",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=30,
        )
        return r.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False
