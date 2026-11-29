"""Single source of truth for web application resource limits.

These constants are shared by the route layer (upload materialisation) and the
service layer (post-decode validation). Keeping them in one module prevents
inconsistent duration/size limits between the two paths.
"""

from __future__ import annotations

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
"""Maximum accepted audio-file size (bytes)."""

MAX_MULTIPART_OVERHEAD_BYTES = 64 * 1024
"""Bounded allowance for multipart boundaries, part headers, and form fields."""

MAX_REQUEST_BODY_BYTES = MAX_UPLOAD_BYTES + MAX_MULTIPART_OVERHEAD_BYTES
"""Maximum complete multipart request size (file limit plus bounded overhead)."""

MAX_DURATION_S = 300.0
"""Maximum accepted audio duration (seconds)."""

FFMPEG_DURATION_GUARD_S = 1.0
"""Extra seconds decoded past MAX_DURATION_S by FFmpeg.

The guard keeps decoding bounded while ensuring that an over-limit recording
still produces an output longer than MAX_DURATION_S, so the service-layer
duration check can reject it rather than silently returning a clipped prefix.
"""

FFMPEG_TIMEOUT_S = 60
"""Wall-clock timeout for the FFmpeg transcode subprocess."""

FFPROBE_TIMEOUT_S = 15
"""Wall-clock timeout for each FFprobe metadata query."""
