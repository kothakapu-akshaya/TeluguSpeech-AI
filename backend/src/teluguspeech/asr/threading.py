"""Explicit CPU thread-setting inspection for controlled research runs.

Environment variables such as ``OMP_NUM_THREADS`` are requests, not proof.
This module reads back the values the installed torch build is actually using
and can refuse a run whose effective settings differ from the frozen protocol.
It is deliberately not called on import and does not change production
defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class ThreadSettingError(RuntimeError):
    """Raised when the effective torch thread settings do not match the protocol."""


@dataclass(frozen=True)
class ThreadSettings:
    intra_op: int
    inter_op: int | None

    def as_dict(self) -> dict[str, int | None]:
        return {"intra_op": self.intra_op, "inter_op": self.inter_op}


def read_thread_settings(torch_module: Any) -> ThreadSettings:
    """Return the effective intra-op and inter-op thread counts."""
    intra = int(torch_module.get_num_threads())
    inter = None
    getter = getattr(torch_module, "get_num_interop_threads", None)
    if callable(getter):
        inter = int(getter())
    return ThreadSettings(intra_op=intra, inter_op=inter)


def configure_thread_settings(
    torch_module: Any,
    *,
    intra_op: int,
    inter_op: int,
) -> ThreadSettings:
    """Request thread counts and return the values that actually took effect.

    ``set_num_interop_threads`` can only run before inter-op work starts, so a
    caller that already executed parallel work must treat a raised
    ``RuntimeError`` as a hard failure rather than as permission to continue.
    """
    if intra_op < 1 or inter_op < 1:
        raise ThreadSettingError(
            f"intra_op and inter_op must be >= 1, got {intra_op}/{inter_op}"
        )
    torch_module.set_num_threads(int(intra_op))
    setter = getattr(torch_module, "set_num_interop_threads", None)
    if callable(setter):
        setter(int(inter_op))
    return read_thread_settings(torch_module)


def require_thread_settings(
    torch_module: Any,
    *,
    intra_op: int,
    inter_op: int,
) -> ThreadSettings:
    """Read back the effective settings and fail if they differ from the protocol."""
    actual = read_thread_settings(torch_module)
    if actual.intra_op != intra_op or actual.inter_op != inter_op:
        raise ThreadSettingError(
            "effective torch threads "
            f"{actual.intra_op}/{actual.inter_op} do not match the required "
            f"{intra_op}/{inter_op}"
        )
    return actual
