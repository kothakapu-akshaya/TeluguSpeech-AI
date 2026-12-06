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

The hashes were recorded from independently verified upstream artifact
metadata and reviewed trusted model artifact verification records. They are
public artifact identities, not weight contents.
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


@dataclass(frozen=True)
class TrustedSupportingFile:
    """Identity of a non-weight snapshot file required for a pinned model."""

    filename: str
    size: int
    sha256: str


@dataclass(frozen=True)
class TrustedCacheAlias:
    """An explicitly approved alternate cache repository for a pinned model.

    The canonical ``(model_id, revision)`` remains the model identity. The
    alias only names the local cache directory that may be searched when the
    canonical cache is absent. It is never a trust anchor and never replaces
    the canonical identity in run metadata.
    """

    model_id: str
    revision: str
    alias_model_id: str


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
        source="upstream LFS object digest recorded in trusted model artifact verification records",
    ),
    _MODEL_B: TrustedIdentity(
        filename="model.safetensors",
        size=966995080,
        sha256="1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
        format="safetensors",
        source="upstream LFS object digest recorded in a trusted model artifact verification record",
    ),
    _MODEL_C: TrustedIdentity(
        filename="model.safetensors",
        size=377771080,
        sha256="e9df26af8b992112061c5f1105847f9f42f637d2ed0db86dea86ecdcf74312b6",
        format="safetensors",
        source="upstream LFS object digest recorded in trusted model artifact verification records",
    ),
}


# Supporting snapshot files recorded from the reviewed upstream model artifacts.
# Only files listed here are required to match; models without an entry keep
# their previous behaviour (weight-only verification).
TRUSTED_SUPPORTING_FILES: dict[tuple[str, str], tuple[TrustedSupportingFile, ...]] = {
    _MODEL_C: (
        TrustedSupportingFile(
            filename="added_tokens.json",
            size=174,
            sha256="44cf5c92c0cf746b061aaf78d5a9e39339cbdd7a24d88de0ff9713e665644486",
        ),
        TrustedSupportingFile(
            filename="config.json",
            size=2214,
            sha256="886ee153fddb5f808959d45f03b18bbcb90d80fe976cb28fca3ee47d7d9ad813",
        ),
        TrustedSupportingFile(
            filename="preprocessor_config.json",
            size=255,
            sha256="e881cb4d0aba9d543f1864fc339ad67169598c8d22b87e9f2690174ebb271129",
        ),
        TrustedSupportingFile(
            filename="special_tokens_map.json",
            size=544,
            sha256="f9562779623742b0cf29dd06839dae511dabd438459dcfb1e6f6314e0972a895",
        ),
        TrustedSupportingFile(
            filename="tokenizer_config.json",
            size=3570,
            sha256="e9059d3ea7228c8cb8e652d6702e503b8c976e7146fabe86bbc12c4ed50848e3",
        ),
        TrustedSupportingFile(
            filename="vocab.json",
            size=880,
            sha256="0bb3ce34c1205943647e3dd89da87574d2c60bf4b4ab7e2dc6be053c1996b1be",
        ),
    ),
}


# Explicit, reviewed cache aliases. Only the exact canonical identity and
# revision can be redirected, and only to the single recorded alias.
TRUSTED_CACHE_ALIASES: dict[tuple[str, str], TrustedCacheAlias] = {
    _MODEL_C: TrustedCacheAlias(
        model_id=_MODEL_C[0],
        revision=_MODEL_C[1],
        alias_model_id="viswamaicoe/swecha-gonthuka-asr",
    ),
}


def lookup_trusted_identity(model_id: str, revision: str) -> TrustedIdentity | None:
    """Return the pinned identity, or ``None`` when this revision is not pinned."""
    return TRUSTED_IDENTITIES.get((model_id, revision))


def lookup_trusted_cache_alias(model_id: str, revision: str) -> TrustedCacheAlias | None:
    """Return the approved cache alias for a pinned model, if one exists."""
    return TRUSTED_CACHE_ALIASES.get((model_id, revision))


def lookup_trusted_supporting_files(
    model_id: str, revision: str
) -> tuple[TrustedSupportingFile, ...]:
    """Return required supporting-file identities for a pinned model."""
    return TRUSTED_SUPPORTING_FILES.get((model_id, revision), ())
