"""Canonical language registry and capability-state helpers.

The single source of truth is ``teluguspeech/data/languages.json`` inside this
package, so the backend works without a frontend source tree. This module only
loads and validates it; it never maintains a second copy of the data.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

REGISTRY_PATH = Path(__file__).resolve().parent / "data" / "languages.json"

CAPABILITIES = (
    "asr",
    "direct_typing",
    "phonetic_typing",
    "translation",
    "interface_localization",
)
CAPABILITY_FIELDS = (
    "advertised",
    "implemented",
    "runtime_verified",
    "available",
    "limitations",
)
SCHEDULED_LANGUAGE_CODES = frozenset({
    "as", "bn", "brx", "doi", "gu", "hi", "kn", "ks", "kok", "mai",
    "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta",
    "te", "ur",
})
REQUIRED_VARIANTS = ("ks-arab", "ks-deva", "sd-arab", "sd-deva",
                     "mni-beng", "mni-mtei", "sat")
PILOT_VERIFIED_TARGETS = frozenset({
    "en", "hi", "ta", "kn", "ur", "mr", "bn", "ml",
    "as", "brx", "doi", "gu", "ks-arab", "kok", "mai", "mni-mtei",
    "ne", "or", "pa", "sa", "sat", "sd-arab", "sd-deva",
})


class RegistryError(ValueError):
    """The canonical registry is missing, malformed or internally inconsistent."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise RegistryError(message)


def validate_registry(data: dict) -> None:
    """Validate uniqueness, coverage, variants and capability-state consistency."""
    _check(isinstance(data, dict), "registry must be an object")
    _check(data.get("schema_version") == 1, "unsupported registry schema_version")
    langs = data.get("languages")
    _check(isinstance(langs, list) and bool(langs), "languages must be a non-empty list")

    ids = [lang.get("id") for lang in langs if isinstance(lang, dict)]
    _check(len(ids) == len(langs), "languages must all be objects")
    _check(len(ids) == len(set(ids)), "duplicate language id in registry")

    bases = {lang.get("language_code") for lang in langs}
    _check(bases == (SCHEDULED_LANGUAGE_CODES | {"en"}),
           "registry must cover exactly the 22 scheduled languages plus English")
    present = set(ids)
    _check(all(v in present for v in REQUIRED_VARIANTS),
           "required script variants are missing from the registry")

    for lang in langs:
        lid = lang["id"]
        _check(isinstance(lang.get("english_name"), str) and bool(lang["english_name"]),
               f"{lid}: missing english_name")
        _check(isinstance(lang.get("native_name"), str) and bool(lang["native_name"]),
               f"{lid}: missing native_name")
        _check(isinstance(lang.get("bcp47"), str) and bool(lang["bcp47"]),
               f"{lid}: missing bcp47 tag")
        _check(lang.get("direction") in ("ltr", "rtl"), f"{lid}: invalid text direction")
        script = lang.get("script")
        _check(isinstance(script, dict) and script.get("code") and script.get("name"),
               f"{lid}: invalid script metadata")
        _check(isinstance(lang.get("indictrans2_tag"), str) and bool(lang["indictrans2_tag"]),
               f"{lid}: missing IndicTrans2 tag")
        caps = lang.get("capabilities")
        _check(isinstance(caps, dict) and set(caps) == set(CAPABILITIES),
               f"{lid}: capabilities must define exactly {CAPABILITIES}")
        for name, state in caps.items():
            _check(isinstance(state, dict) and all(f in state for f in CAPABILITY_FIELDS),
                   f"{lid}.{name}: incomplete capability state")
            advertised = state["advertised"]
            implemented = state["implemented"]
            verified = state["runtime_verified"]
            available = state["available"]
            for flag in (advertised, implemented, verified, available):
                _check(isinstance(flag, bool), f"{lid}.{name}: flags must be boolean")
            _check(isinstance(state["limitations"], str),
                   f"{lid}.{name}: limitations must be a string")
            # runtime_verified may be true from a local pilot even when the
            # application code path is not implemented (F4 translation).
            # available, however, requires a real implemented code path.
            _check(implemented or not available,
                   f"{lid}.{name}: available requires implemented")
            _check(advertised or not implemented,
                   f"{lid}.{name}: implemented capability must be advertised")

    verified_targets = set(data.get("pilot_verified_translation_targets", []))
    _check(verified_targets == PILOT_VERIFIED_TARGETS,
           "pilot_verified_translation_targets disagrees with registry capabilities")
    for lang in langs:
        # Use the full id: script variants share a language_code but differ in
        # validation status (e.g. ks-arab passed, ks-deva did not).
        expected = lang["id"] in verified_targets
        state = lang["capabilities"]["translation"]
        _check(state["runtime_verified"] == expected,
               f"{lang['id']}: translation runtime_verified disagrees with pilot list")
        expected_enabled = lang["id"] in verified_targets
        _check(state["implemented"] is expected_enabled and state["available"] is expected_enabled,
               f"{lang['id']}: production translation availability disagrees with pilot targets")


@lru_cache(maxsize=1)
def load_registry() -> dict:
    """Load and validate the canonical registry (cached for the process lifetime)."""
    try:
        data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RegistryError(f"could not read canonical registry: {exc}") from exc
    validate_registry(data)
    return data


def languages() -> list[dict]:
    return load_registry()["languages"]


def get_language(language_id: str) -> dict | None:
    return next((lang for lang in languages() if lang["id"] == language_id), None)


def capability(language_id: str, name: str) -> dict | None:
    lang = get_language(language_id)
    return None if lang is None else lang["capabilities"][name]


def supported_capabilities(language_id: str) -> list[str]:
    lang = get_language(language_id)
    if lang is None:
        return []
    return [name for name, state in lang["capabilities"].items()
            if state["advertised"] and state["available"]]


def languages_response() -> dict:
    """Payload for GET /api/languages. No model access, no network, no side effects."""
    registry = load_registry()
    scripts: dict[str, dict] = {}
    for lang in registry["languages"]:
        entry = scripts.setdefault(lang["script"]["code"], {
            "code": lang["script"]["code"],
            "name": lang["script"]["name"],
            "directions": [],
        })
        if lang["direction"] not in entry["directions"]:
            entry["directions"].append(lang["direction"])
    return {
        "schema_version": registry["schema_version"],
        "languages": registry["languages"],
        "capability_fields": list(CAPABILITY_FIELDS),
        "scripts": [scripts[key] for key in sorted(scripts)],
        "pilot_verified_translation_targets": registry["pilot_verified_translation_targets"],
        "translation_service": {
            # Static capability: code exists and targets were piloted. Dynamic
            # readiness is reported separately via /health and translation_runtime.
            "advertised": True,
            "implemented": True,
            "runtime_verified": True,
            "available": True,
            "limitations": (
                "Local offline service for eight pilot-verified targets; no linguistic "
                "quality guarantee. Actual runtime readiness is reported separately "
                "by /health and the translation_runtime field."
            ),
        },
        "notes": registry["notes"],
    }


__all__ = [
    "RegistryError", "validate_registry", "load_registry", "languages",
    "get_language", "capability", "supported_capabilities", "languages_response",
]
