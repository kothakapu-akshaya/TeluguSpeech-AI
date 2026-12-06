"""Independently recorded identities for pinned research weight artifacts.

A caller-provided SHA-256 only proves that a file matches the value the caller
supplied. It does not prove that the caller supplied the intended value. For
weight files, the identity therefore has to come from a record that is
independent of the run configuration.

This module is the single trust source for research ASR weight files. Entries
are pinned by model ID and commit revision. A configured artifact must match
the pinned filename, size and SHA-256 exactly. New models are added here only
through a reviewed code change; there is no runtime registration, discovery or
download path.

The hashes were recorded from the upstream repository metadata and the WP1/WP2
private acquisition inventories. They are public artifact identities, not
weight contents.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrustedIdentity:
    """The independently recorded identity of one pinned weight file."""

    filename: str
    size: int
    sha256: str
    format: str
    source: str


_MODEL_A = ("vasista22/whisper-telugu-small", "717212f9c4c16a78a86ddcb98f93c7f73ef8a5cc")
_MODEL_B = ("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d")
_MODEL_C = (
    "swechatelangana/swecha-gonthuka-asr",
    "72dd62ff8ce62a053acbf9ba236a1c53dd2ba875",
)

TRUSTED_IDENTITIES: dict[tuple[str, str], TrustedIdentity] = {
    _MODEL_A: TrustedIdentity(
        filename="pytorch_model.bin",
        size=967099139,
        sha256="c78c51ce67e379fac27f6a457bf193f0bef276c637e26778f96450d8e44888b1",
        format="pytorch",
        source="upstream LFS object digest recorded in the WP1/WP4 private inventories",
    ),
    _MODEL_B: TrustedIdentity(
        filename="model.safetensors",
        size=966995080,
        sha256="1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
        format="safetensors",
        source="upstream LFS object digest recorded in the WP2 private acquisition record",
    ),
    _MODEL_C: TrustedIdentity(
        filename="model.safetensors",
        size=377771080,
        sha256="e9df26af8b992112061c5f1105847f9f42f637d2ed0db86dea86ecdcf74312b6",
        format="safetensors",
        source="upstream LFS object digest recorded in the WP1/WP2 private inventories",
    ),
}


def lookup_trusted_identity(model_id: str, revision: str) -> TrustedIdentity | None:
    """Return the pinned identity, or ``None`` when this revision is not pinned."""
    return TRUSTED_IDENTITIES.get((model_id, revision))
