"""Canonical registry and additive language-discovery endpoint tests."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.applications import Starlette

from teluguspeech.languages import (
    SCHEDULED_LANGUAGE_CODES,
    RegistryError,
    capability,
    get_language,
    languages,
    languages_response,
    load_registry,
    supported_capabilities,
    validate_registry,
)
from teluguspeech.web.routes import build_routes


def test_registry_is_packaged_with_backend():
    import teluguspeech.languages as registry_module

    path = registry_module.REGISTRY_PATH
    assert path.is_file()
    assert path.parent == Path(registry_module.__file__).resolve().parent / "data"
    registry_module.load_registry.cache_clear()
    # No frontend source tree is required to load the registry.
    assert registry_module.load_registry()["schema_version"] == 1


def test_official_indicxlit_telugu_code_is_tel():
    telugu = get_language("te")
    assert telugu is not None
    assert telugu["indicxlit_code"] == "te"  # official IndicXlit v1.0 lang_list.txt
    assert telugu["language_code"] == "te"   # canonical app identifier
    assert telugu["capabilities"]["phonetic_typing"]["available"] is False


def test_registry_ids_are_unique_and_complete():
    entries = languages()
    ids = [entry["id"] for entry in entries]
    assert len(ids) == len(set(ids)) == 26
    bases = {entry["language_code"] for entry in entries}
    assert bases == (SCHEDULED_LANGUAGE_CODES | {"en"})
    assert len(SCHEDULED_LANGUAGE_CODES) == 22


def test_registry_script_variants_are_explicit():
    by_id = {entry["id"]: entry for entry in languages()}
    assert by_id["ks-arab"]["script"]["code"] == "Arab"
    assert by_id["ks-arab"]["direction"] == "rtl"
    assert by_id["ks-deva"]["script"]["code"] == "Deva"
    assert by_id["sd-arab"]["script"]["code"] == "Arab"
    assert by_id["sd-deva"]["script"]["code"] == "Deva"
    assert by_id["mni-beng"]["script"]["code"] == "Beng"
    assert by_id["mni-mtei"]["script"]["code"] == "Mtei"
    assert by_id["sat"]["script"]["code"] == "Olck"


def test_official_model_tags_are_used():
    by_id = {entry["id"]: entry for entry in languages()}
    assert by_id["te"]["indictrans2_tag"] == "tel_Telu"
    assert by_id["ur"]["indictrans2_tag"] == "urd_Arab"
    assert by_id["en"]["indictrans2_tag"] == "eng_Latn"
    assert by_id["te"]["indicxlit_code"] == "te"
    assert by_id["sat"]["indicxlit_code"] is None


def test_capability_states_are_consistent():
    assert validate_registry(load_registry()) is None  # returns None on success
    for entry in languages():
        for state in entry["capabilities"].values():
            if state["available"]:
                assert state["implemented"] and state["advertised"]
            if state["implemented"]:
                assert state["advertised"]


def test_pilot_verification_is_not_service_availability():
    urdu = get_language("ur")
    assert urdu is not None
    assert urdu["capabilities"]["translation"]["runtime_verified"] is True
    assert urdu["capabilities"]["translation"]["implemented"] is True
    assert urdu["capabilities"]["translation"]["available"] is True
    kashmiri_deva = get_language("ks-deva")
    assert kashmiri_deva is not None
    assert kashmiri_deva["capabilities"]["translation"]["runtime_verified"] is False
    assert kashmiri_deva["capabilities"]["translation"]["available"] is False
    assert sum(lang["capabilities"]["translation"]["available"] for lang in languages()) == 23
    payload = languages_response()
    assert payload["translation_service"]["implemented"] is True


def test_interface_localization_coverage_and_review_status():
    enabled = [entry for entry in languages()
               if entry["capabilities"]["interface_localization"]["available"]]
    assert len(enabled) == 17
    by_id = {entry["id"]: entry for entry in languages()}
    for unavailable in ("ks-deva", "mni-beng", "brx", "kok", "or", "sd-arab"):
        assert by_id[unavailable]["capabilities"]["interface_localization"]["available"] is False
    assert by_id["as"]["localization_review"] == "machine_translated_provisional"
    assert by_id["te"]["localization_review"] == "existing_translation"


def test_unsupported_capability_handling():
    assert get_language("xx") is None
    assert capability("xx", "asr") is None
    assert supported_capabilities("xx") == []
    telugu = supported_capabilities("te")
    assert "asr" in telugu and "direct_typing" in telugu
    assert "translation" not in telugu and "phonetic_typing" not in telugu
    for entry in languages():
        assert entry["capabilities"]["phonetic_typing"]["available"] is False
        assert entry["capabilities"]["phonetic_typing"]["runtime_verified"] is False


def test_validation_rejects_duplicates_and_inconsistent_state():
    bad = copy.deepcopy(load_registry())
    bad["languages"][1]["id"] = bad["languages"][0]["id"]
    with pytest.raises(RegistryError, match="duplicate"):
        validate_registry(bad)

    bad = copy.deepcopy(load_registry())
    bad["languages"][0]["capabilities"]["asr"]["available"] = True
    with pytest.raises(RegistryError, match="available requires implemented"):
        validate_registry(bad)


@pytest.mark.anyio
async def test_language_discovery_endpoint_is_additive_and_offline():
    app = Starlette(routes=build_routes())
    # No service state is set: discovery must still work without a model.
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as client:
        response = await client.get("/api/languages")
    assert response.status_code == 200
    body = response.json()
    assert body["schema_version"] == 1
    assert len(body["languages"]) == 26
    assert body["translation_service"]["implemented"] is True
    assert body["translation_runtime"]["available"] is False  # no service on this bare app
    assert any(script["code"] == "Arab" and "rtl" in script["directions"]
               for script in body["scripts"])
    # Existing endpoints remain registered.
    routes = {route.path for route in app.routes}
    assert {"/health", "/api/formats", "/transcribe", "/api/transcribe"} <= routes
