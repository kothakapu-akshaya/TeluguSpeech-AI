"""Translation protocol, service lifecycle and API tests using fakes only."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.applications import Starlette

from teluguspeech.translation import (
    TranslationBusy,
    TranslationInferenceFailed,
    TranslationInvalidInput,
    TranslationMalformedResponse,
    TranslationService,
    TranslationTimeout,
    TranslationUnavailable,
    TranslationUnsupportedLanguage,
    chunk_text,
)
from teluguspeech.translation_config import TranslationConfig
from teluguspeech.translation_protocol import (
    MODELS,
    ProtocolError,
    TokenLimitExceeded,
    decode,
    encode,
    error_response,
    ok_response,
    validate_request,
    validate_response,
    validate_token_limit,
)
from teluguspeech.web.routes import build_routes


def config_for(tmp_path, **overrides):
    python = tmp_path / "python"
    worker = tmp_path / "worker.py"
    python.write_text("x")
    worker.write_text("x")
    values = {
        "python": python, "worker": worker, "models_dir": tmp_path / "models",
        "queue_wait_s": 0.05, "inference_timeout_s": 0.2, "worker_timeout_s": 0.2,
        "max_text_chars": 200, "chunk_chars": 60, "max_chunks": 8,
        "request_timeout_s": 5.0, "max_body_bytes": 64 * 1024,
    }
    values.update(overrides)
    return TranslationConfig(**values)


def test_token_limit_matches_local_model_config():
    import json
    import re

    worker_source = (
        Path(__file__).resolve().parents[1] / "src" / "teluguspeech" / "translation_worker.py"
    ).read_text(encoding="utf-8")
    declared = re.search(r"MAX_INPUT_TOKENS\s*=\s*(\d+)", worker_source)
    assert declared is not None
    max_input_tokens = int(declared.group(1))

    config_path = (
        Path.home() / ".cache" / "teluguspeech-ai" / "models" / "indictrans2"
        / "ffb7582b6d43791f1fb26b2153fc065f2e9ea575" / "config.json"
    )
    if not config_path.is_file():
        pytest.skip("model artifacts are not installed")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert max_input_tokens == config["max_source_positions"] == 256


def test_long_multiline_chunking_covers_every_character():
    text = ("ప్రథమ వాక్యం.\n\nరెండో వాక్యం, మూడోది!\n"
            "నాల్గో వాక్యం? ఐదోది। చివరి వాక్యం.")
    chunks = chunk_text(text, 28, 12)
    assert "".join(chunks) == text
    assert all(chunk.strip() for chunk in chunks)


def test_protocol_roundtrip_and_validation():
    message = {"id": "r1", "type": "init", "model": "indic-en"}
    assert decode(encode(message)) == message
    with pytest.raises(ProtocolError):
        decode("{not json")
    with pytest.raises(ProtocolError):
        validate_request({"id": "r1", "type": "unknown"})
    with pytest.raises(ProtocolError):
        validate_request({"id": "r1", "type": "translate", "text": "  ",
                          "source_tag": "tel_Telu", "target_tag": "hin_Deva",
                          "target_language": "hi"})
    kind, payload = validate_request(message)
    assert (kind, payload["model"]) == ("init", "indic-en")
    assert validate_response(ok_response("r1", {"translation": "x"}), "r1")["translation"] == "x"
    assert validate_response(error_response("r1", "BOOM", "x"), "r1")["code"] == "BOOM"
    with pytest.raises(ProtocolError):
        validate_response(ok_response("other", {"translation": "x"}), "r1")


def test_translation_token_limit_boundary():
    validate_token_limit(256, 256)
    with pytest.raises(TokenLimitExceeded, match="model position limit"):
        validate_token_limit(257, 256)


def test_chunking_preserves_all_text_and_bounds():
    text = "ఒక వాక్యం. రెండో వాక్యం!\nమూడో వాక్యం? నాల్గోది।"
    chunks = chunk_text(text, 20, 10)
    assert "".join(chunks) == text
    assert len(chunks) > 1
    with pytest.raises(TranslationInvalidInput):
        chunk_text("  ", 20, 10)
    with pytest.raises(TranslationInvalidInput):
        chunk_text("a" * 400, 60, 2)


@pytest.mark.anyio
async def test_translate_success_and_model_selection(tmp_path):
    service = TranslationService(config_for(tmp_path), check_readiness=False)
    calls = []

    async def fake_call(key, payload):
        calls.append((key, payload["target_language"], payload["text"]))
        return {"translation": "translated", "model_id": MODELS[key].model_id,
                "inference_s": 0.5, "segment_count": 1}

    service._call_worker = fake_call
    result = await service.translate("నమస్తే", "te", "hi", "req-1")
    assert result["translation"] == "translated"
    assert result["request_id"] == "req-1"
    assert result["segment_count"] == 1
    assert calls[0][0] == "indic-indic"

    calls.clear()
    await service.translate("నమస్తే", "te", "en", "req-2")
    assert calls[0][0] == "indic-en"


@pytest.mark.anyio
async def test_input_validation(tmp_path):
    service = TranslationService(config_for(tmp_path), check_readiness=False)
    with pytest.raises(TranslationInvalidInput):
        await service.translate("  ", "te", "hi", "r")
    with pytest.raises(TranslationInvalidInput):
        await service.translate("a" * 300, "te", "hi", "r")
    with pytest.raises(TranslationUnsupportedLanguage):
        await service.translate("హలో", "hi", "en", "r")
    with pytest.raises(TranslationUnsupportedLanguage):
        # ks-deva failed F8A script validation and is deliberately not enabled.
        await service.translate("హలో", "te", "ks-deva", "r")


@pytest.mark.anyio
async def test_identity_target_uses_no_worker(tmp_path):
    service = TranslationService(config_for(tmp_path), check_readiness=False)

    async def forbidden(*_args, **_kwargs):
        raise AssertionError("identity translation must not call a worker")

    service._call_worker = forbidden
    result = await service.translate("నమస్తే", "te", "te", "r")
    assert result["translation"] == "నమస్తే"
    assert result["model_id"] == "identity"


@pytest.mark.anyio
async def test_worker_failure_and_malformed_response(tmp_path):
    service = TranslationService(config_for(tmp_path), check_readiness=False)

    async def failing(*_args, **_kwargs):
        raise TranslationInferenceFailed("worker crashed")

    service._call_worker = failing
    with pytest.raises(TranslationInferenceFailed):
        await service.translate("హలో", "te", "hi", "r")

    async def malformed(*_args, **_kwargs):
        return {"no_translation": True}

    service._call_worker = malformed
    with pytest.raises(TranslationMalformedResponse):
        await service.translate("హలో", "te", "hi", "r")


@pytest.mark.anyio
async def test_busy_queue_is_bounded(tmp_path):
    service = TranslationService(config_for(tmp_path, queue_wait_s=0.01), check_readiness=False)
    started = asyncio.Event()

    async def slow(*_args, **_kwargs):
        started.set()
        await asyncio.sleep(0.2)
        return {"translation": "ok", "model_id": "m", "inference_s": 0.1}

    service._call_worker = slow
    first = asyncio.create_task(service.translate("హలో", "te", "hi", "r1"))
    await started.wait()
    with pytest.raises(TranslationBusy):
        await service.translate("హలో", "te", "hi", "r2")
    await first


@pytest.mark.anyio
async def test_timeout_stops_worker(tmp_path):
    service = TranslationService(config_for(tmp_path), check_readiness=False)
    stops = []

    async def fake_start(key):
        service._proc = MagicMock(returncode=None)
        service._model_key = key

    async def fake_request(*_args, **_kwargs):
        raise TranslationTimeout("worker timed out")

    async def fake_stop():
        stops.append(True)

    service._start_worker = fake_start
    service._request = fake_request
    service._stop_worker = fake_stop
    with pytest.raises(TranslationTimeout):
        await service.translate("హలో", "te", "hi", "r")
    assert stops == [True]
    assert service._live == 0


@pytest.mark.anyio
async def test_cancellation_cleans_worker_before_releasing_capacity(tmp_path):
    service = TranslationService(config_for(tmp_path), check_readiness=False)
    started = asyncio.Event()
    stops = []

    async def slow(*_args, **_kwargs):
        started.set()
        await asyncio.sleep(0.5)
        return {"translation": "ok", "model_id": "m", "inference_s": 0.1}

    async def fake_stop():
        stops.append(True)
        return 0.01

    service._call_worker = slow
    service._stop_worker = fake_stop
    task = asyncio.create_task(service.translate("హలో", "te", "hi", "r1"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stops == [True]
    assert service._live == 0
    assert service._lock.locked() is False


@pytest.mark.anyio
async def test_init_response_without_translation_is_valid(tmp_path, monkeypatch):
    service = TranslationService(config_for(tmp_path))

    class Stream:
        def write(self, _data):
            return None

        async def drain(self):
            return None

        async def readline(self):
            return b'{"id":"i1","ok":true,"result":{"verified":true,"model":"indic-en"}}\n'

    proc = MagicMock(stdin=Stream(), stdout=Stream(), returncode=None)
    result = await service._request(proc, {"id": "i1", "type": "init"}, 1.0)
    assert result["verified"] is True


@pytest.mark.anyio
async def test_worker_token_limit_response_is_client_input_error(tmp_path):
    service = TranslationService(config_for(tmp_path), check_readiness=False)

    class Stream:
        def write(self, _data):
            return None

        async def drain(self):
            return None

        async def readline(self):
            return encode(error_response(
                "r1", "INVALID_REQUEST", "input exceeds model position limit; shorten the text",
            )).encode("utf-8")

    proc = MagicMock(stdin=Stream(), stdout=Stream(), returncode=None)
    with pytest.raises(TranslationInvalidInput, match="model position limit"):
        await service._request(proc, {"id": "r1", "type": "translate"}, 1.0)


@pytest.mark.anyio
async def test_worker_switch_stops_and_confirms_cleanup(tmp_path, monkeypatch):
    service = TranslationService(config_for(tmp_path))
    created = []

    class FakeStream:
        def __init__(self):
            self.writes = []
            self.closed = False

        def write(self, data):
            self.writes.append(data)

        async def drain(self):
            return None

        async def readline(self):
            return b""

        def close(self):
            self.closed = True

    class FakeProcess:
        def __init__(self):
            self.returncode = None
            self.stdin = FakeStream()
            self.stdout = FakeStream()
            self.terminated = False
            self.waited = False

        async def wait(self):
            self.waited = True
            self.returncode = 0
            return 0

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.returncode = -9

    async def fake_spawn(*_args, **_kwargs):
        proc = FakeProcess()
        created.append(proc)
        return proc

    async def fake_request(_self, _proc, message, _timeout):
        if message["type"] == "init":
            return {"verified": True, "model": message["model"]}
        return {"translation": "ok", "model_id": "m", "inference_s": 0.1}

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(TranslationService, "_request", fake_request)

    await service._call_worker("indic-en", {"text": "x"})
    assert service.status()["loaded_checkpoint"] == "indic-en"
    await service._call_worker("indic-indic", {"text": "x"})
    assert service.status()["loaded_checkpoint"] == "indic-indic"
    assert len(created) == 2
    assert created[0].waited is True and created[0].stdin.closed is True
    await service.shutdown()
    assert created[1].waited is True


@pytest.mark.anyio
async def test_missing_environment_and_artifacts(tmp_path):
    config = config_for(tmp_path)
    config = TranslationConfig(**{**config.__dict__, "python": tmp_path / "missing"})
    service = TranslationService(config)
    with pytest.raises(TranslationUnavailable):
        await service.translate("హలో", "te", "hi", "r")
    status = service.status()
    assert status["environment_available"] is False
    assert status["available_targets"] == []


def test_worker_environment_allowlist(monkeypatch):
    monkeypatch.setenv("HOME", "/tmp/home")
    monkeypatch.setenv("PATH", "/trusted/bin")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setenv("HF_TOKEN", "secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    env = TranslationService._worker_env()
    assert env["HOME"] == "/tmp/home"
    assert env["PATH"] == "/trusted/bin"
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert "HF_TOKEN" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env


def test_status_distinguishes_presence_from_verified_integrity(tmp_path):
    config = config_for(tmp_path)
    for spec in MODELS.values():
        directory = tmp_path / "models" / spec.directory_name
        directory.mkdir(parents=True)
        (directory / "model.safetensors").write_bytes(b"present-but-not-trusted")
    config = TranslationConfig(
        **{**config.__dict__, "models_dir": tmp_path / "models"}
    )
    service = TranslationService(config, check_readiness=False)
    status = service.status()
    assert status["artifacts_available"] is False
    assert all(item["available"] for item in status["artifacts"].values())
    assert all(item["verified"] is False for item in status["artifacts"].values())
    assert all(item["verification_error"] for item in status["artifacts"].values())
    assert status["available_targets"] == []


@pytest.mark.anyio
async def test_translate_api_and_asr_still_available(tmp_path):
    app = Starlette(routes=build_routes())
    fake = MagicMock()
    fake.config = config_for(tmp_path)
    fake.status.return_value = {
        "environment_available": True, "artifacts_available": True,
        "worker_running": False, "loaded_checkpoint": None,
        "available_targets": ["hi", "en"], "busy": False,
    }

    async def fake_translate(text, source, target, rid):
        return {"translation": "नमस्ते", "source_language": source,
                "target_language": target, "request_id": rid,
                "model_id": "m", "inference_s": 1.0, "segment_count": 1}

    fake.translate = fake_translate
    app.state.translation_service = fake
    app.state.service = MagicMock(inflight=0, rejected_busy=0)
    app.state.load_error = None
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as client:
        health = await client.get("/health")
        assert health.json()["status"] == "ok"
        assert health.json()["translation"]["available_targets"] == ["hi", "en"]
        languages = await client.get("/api/languages")
        assert languages.json()["translation_runtime"]["available"] is True
        good = await client.post("/api/translate", json={
            "text": "నమస్తే", "source_language": "te", "target_language": "hi",
        })
        assert good.status_code == 200
        assert good.json()["translation"] == "नमस्ते"
        assert good.json()["request_id"]
        bad = await client.post("/api/translate", json={"text": 1})
        assert bad.status_code == 400
        assert bad.json()["error_code"] == "INVALID_TRANSLATION_INPUT"
        assert bad.json()["request_id"]


@pytest.mark.anyio
async def test_api_body_limit_and_strict_fields(tmp_path):
    app = Starlette(routes=build_routes())
    service = MagicMock()
    service.config = config_for(tmp_path)
    app.state.translation_service = service
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as client:
        oversized = await client.post("/api/translate", content=b"x" * (64 * 1024 + 1),
                                      headers={"content-type": "application/json"})
        assert oversized.status_code == 413
        assert oversized.json()["error_code"] == "TOO_LARGE"
        malformed = await client.post("/api/translate", content=b"{oops",
                                      headers={"content-type": "application/json"})
        assert malformed.status_code == 400
        assert malformed.json()["error_code"] == "INVALID_TRANSLATION_INPUT"
        extra = await client.post("/api/translate", json={
            "text": "x", "source_language": "te", "target_language": "hi", "extra": 1,
        })
        assert extra.status_code == 400
        assert "exactly" in extra.json()["message"]
        assert service.translate.call_count == 0


def test_expanded_whitelist_and_script_variants():
    from teluguspeech.translation_protocol import ENABLED_TARGETS, TARGET_TAGS

    assert len(ENABLED_TARGETS - {"te"}) == 23
    assert {"ks-arab", "sd-arab", "sd-deva", "mni-mtei"} <= ENABLED_TARGETS
    assert "ks-deva" not in ENABLED_TARGETS
    assert "mni-beng" not in ENABLED_TARGETS
    assert TARGET_TAGS["mni-mtei"] == "mni_Mtei"


@pytest.mark.anyio
async def test_api_reports_unavailable_runtime(tmp_path):
    app = Starlette(routes=build_routes())
    service = TranslationService(config_for(tmp_path))  # interpreter exists, artifacts absent
    app.state.translation_service = service
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://t") as client:
        health = await client.get("/health")
        assert health.json()["translation"]["available_targets"] == []
        languages = await client.get("/api/languages")
        assert languages.json()["translation_runtime"]["available"] is False
        response = await client.post("/api/translate", json={
            "text": "నమస్తే", "source_language": "te", "target_language": "hi",
        })
        assert response.status_code == 503
        assert response.json()["error_code"] == "TRANSLATION_UNAVAILABLE"


@pytest.mark.anyio
async def test_readiness_gate_and_overall_deadline(tmp_path):
    config = config_for(tmp_path, request_timeout_s=0.05)
    service = TranslationService(config)
    with pytest.raises(TranslationUnavailable):
        await service.translate("హలో", "te", "hi", "r")

    service = TranslationService(config, check_readiness=False)
    gate = asyncio.Semaphore(1)
    service.heavy_gate = gate
    stops = []

    async def slow(*_args, **_kwargs):
        await asyncio.sleep(0.5)
        return {"translation": "ok", "model_id": "m", "inference_s": 0.1}

    async def stop():
        stops.append(True)

    service._call_worker = slow
    service._stop_worker = stop
    with pytest.raises(TranslationTimeout):
        await service.translate("హలో", "te", "hi", "r")
    assert stops == [True]
    assert gate.locked() is False
    assert service._live == 0
    assert service._lock.locked() is False


@pytest.mark.anyio
async def test_gate_released_after_success_and_failure(tmp_path):
    for fail in (False, True):
        gate = asyncio.Semaphore(1)
        service = TranslationService(config_for(tmp_path), heavy_gate=gate, check_readiness=False)

        async def call(*_args, should_fail=fail, **_kwargs):
            if should_fail:
                raise TranslationInferenceFailed("boom")
            return {"translation": "ok", "model_id": "m", "inference_s": 0.1}

        service._call_worker = call
        with contextlib.suppress(TranslationInferenceFailed):
            await service.translate("హలో", "te", "hi", "r")
        assert gate.locked() is False
        assert service._lock.locked() is False
        assert service._live == 0
