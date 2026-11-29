"""Parent-side translation service: bounded queue, one in-flight request, worker ownership."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import time

from .translation_config import TranslationConfig
from .translation_protocol import (
    ENABLED_TARGETS,
    SOURCE_TAG,
    SUPPORTED_SOURCE,
    TARGET_TAGS,
    decode,
    encode,
    new_request_id,
    validate_response,
)


class TranslationError(Exception):
    code = "TRANSLATION_FAILED"
    status = 500


class TranslationInvalidInput(TranslationError):
    code = "INVALID_TRANSLATION_INPUT"
    status = 400


class TranslationUnsupportedLanguage(TranslationError):
    code = "UNSUPPORTED_LANGUAGE"
    status = 400


class TranslationUnavailable(TranslationError):
    code = "TRANSLATION_UNAVAILABLE"
    status = 503


class TranslationBusy(TranslationError):
    code = "TRANSLATION_BUSY"
    status = 429


class TranslationTimeout(TranslationError):
    code = "TRANSLATION_TIMEOUT"
    status = 504


class TranslationInferenceFailed(TranslationError):
    code = "TRANSLATION_FAILED"
    status = 500


class TranslationMalformedResponse(TranslationError):
    code = "MALFORMED_RESPONSE"
    status = 500


_SENTENCE_BOUNDARY = re.compile(r"([.!?।]+\s*|\n+)")


def chunk_text(text: str, max_chars: int, max_chunks: int) -> list[str]:
    """Sentence/paragraph-aware chunking that preserves separators and order.

    Raises TranslationInvalidInput rather than silently dropping any text.
    """
    if not isinstance(text, str) or not text.strip():
        raise TranslationInvalidInput("text must be non-empty")
    units: list[str] = []
    for index, part in enumerate(_SENTENCE_BOUNDARY.split(text)):
        if not part:
            continue
        if index % 2 == 1:  # separator following a sentence
            if units:
                units[-1] += part
            else:
                units.append(part)
        else:
            units.append(part)
    rebuilt = "".join(units)
    if rebuilt != text:  # never lose text to a regex edge case
        raise TranslationInvalidInput("text could not be chunked without loss")

    chunks: list[str] = []
    current = ""
    for unit in units:
        while len(unit) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            cut = unit.rfind(" ", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            chunks.append(unit[:cut])
            unit = unit[cut:]
        if len(current) + len(unit) > max_chars and current:
            chunks.append(current)
            current = ""
        current += unit
    if current:
        chunks.append(current)
    if not chunks or "".join(chunks) != text:
        raise TranslationInvalidInput("text could not be chunked without loss")
    if len(chunks) > max_chunks:
        raise TranslationInvalidInput(
            f"text requires {len(chunks)} chunks; limit is {max_chunks}"
        )
    return chunks


class TranslationService:
    def __init__(self, config: TranslationConfig | None = None,
                 heavy_gate: asyncio.Semaphore | None = None,
                 check_readiness: bool = True):
        self.config = config or TranslationConfig.from_env()
        self.heavy_gate = heavy_gate
        self.check_readiness = check_readiness
        self._lock = asyncio.Lock()
        self._proc: asyncio.subprocess.Process | None = None
        self._model_key: str | None = None
        self._live = 0
        self._rejected_busy = 0
        self._shutting_down = False
        self._last_load_s: float | None = None
        self._last_switch_s: float | None = None
        self._artifact_verification: dict[str, tuple[tuple, bool, str | None]] = {}

    # ---------------- readiness / observability ----------------
    def status(self) -> dict:
        readiness = self.config.readiness()
        artifacts = readiness["artifacts"]
        artifacts_ready = all(item["available"] for item in artifacts.values())
        if artifacts_ready:
            from .translation_protocol import MODELS
            from .trusted_artifacts import verify_directory

            for key, spec in MODELS.items():
                directory = self.config.models_dir / spec.directory_name
                try:
                    signature = tuple(
                        sorted(
                            (str(path.relative_to(directory)), path.stat().st_ino,
                             path.stat().st_mtime_ns, path.stat().st_size)
                            for path in directory.rglob("*")
                            if path.is_symlink() or path.is_file() or path.is_dir()
                        )
                    )
                except OSError:
                    signature = ()
                cached = self._artifact_verification.get(key)
                if cached is not None and cached[0] == signature:
                    verified, verification_error = cached[1], cached[2]
                else:
                    try:
                        verify_directory(directory, spec)
                        verified, verification_error = True, None
                    except Exception as exc:  # noqa: BLE001 - readiness must stay metadata-safe
                        verified, verification_error = False, str(exc)
                    self._artifact_verification[key] = (signature, verified, verification_error)
                artifacts[key]["verified"] = verified
                artifacts[key]["verification_error"] = verification_error
                artifacts_ready = artifacts_ready and verified
        else:
            for item in artifacts.values():
                item["verified"] = False
                item["verification_error"] = "artifact is not present"
        available = (
            sorted(ENABLED_TARGETS - {SUPPORTED_SOURCE})
            if readiness["environment_available"] and readiness["worker_script_available"]
            and artifacts_ready and not self._shutting_down
            else []
        )
        return {
            "environment_available": readiness["environment_available"],
            "worker_script_available": readiness["worker_script_available"],
            "artifacts": artifacts,
            "artifacts_available": artifacts_ready,
            "worker_running": self._proc is not None and self._proc.returncode is None,
            "loaded_checkpoint": self._model_key,
            "available_targets": available,
            "busy": self._live > 0,
            "rejected_busy": self._rejected_busy,
            "last_load_s": self._last_load_s,
            "last_switch_s": self._last_switch_s,
        }

    # ---------------- worker ownership ----------------
    @staticmethod
    def _worker_env() -> dict[str, str]:
        allow = (
            "HOME", "XDG_CACHE_HOME", "PATH", "LANG", "LC_ALL",
            "TELUGUSPEECH_TRANSLATE_MODELS_DIR",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
        env = {key: os.environ[key] for key in allow if os.environ.get(key)}
        env["PYTHONUNBUFFERED"] = "1"
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE",
                    "HF_HUB_DISABLE_IMPLICIT_TOKEN", "HF_HUB_DISABLE_TELEMETRY"):
            env[key] = "1"
        return env

    async def _stop_worker(self) -> float | None:
        if self._proc is None:
            return None
        started = time.perf_counter()
        proc = self._proc
        self._proc = None
        self._model_key = None
        try:
            if proc.stdin is not None and proc.returncode is None:
                proc.stdin.write(encode({"id": new_request_id(), "type": "shutdown"}).encode())
                await proc.stdin.drain()
            if proc.stdin is not None:
                proc.stdin.close()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()
        elapsed = round(time.perf_counter() - started, 3)
        self._last_switch_s = elapsed
        return elapsed

    async def _start_worker(self, key: str) -> None:
        if not self.config.python.is_file() or not self.config.worker.is_file():
            raise TranslationUnavailable("translation environment is not installed")
        self._proc = await asyncio.create_subprocess_exec(
            str(self.config.python), str(self.config.worker),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=None,
            env=self._worker_env(),
        )
        init_id = new_request_id()
        response = await self._request(self._proc, {
            "id": init_id, "type": "init", "model": key,
        }, self.config.worker_timeout_s)
        if response.get("verified") is not True:
            raise TranslationUnavailable("model artifacts failed verification")
        self._model_key = key

    async def _request(self, proc: asyncio.subprocess.Process, message: dict,
                       timeout: float) -> dict:
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(encode(message).encode("utf-8"))
            await proc.stdin.drain()
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout)
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            raise TranslationInferenceFailed(f"worker stream failure: {exc}") from exc
        except TimeoutError as exc:
            raise TranslationTimeout("translation worker timed out") from exc
        if not line:
            raise TranslationInferenceFailed("worker exited without a response")
        try:
            response = decode(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise TranslationMalformedResponse("worker produced invalid JSON") from exc
        if response.get("id") != message["id"]:
            raise TranslationMalformedResponse("worker response id mismatch")
        if not isinstance(response.get("ok"), bool):
            raise TranslationMalformedResponse("worker response ok flag missing")
        if response["ok"]:
            try:
                result = validate_response(response, message["id"])
            except ValueError as exc:
                raise TranslationMalformedResponse(str(exc)) from exc
            if not isinstance(result, dict):
                raise TranslationMalformedResponse("worker result is not an object")
            if message.get("type") == "translate" and "translation" not in result:
                raise TranslationMalformedResponse("worker result missing translation")
            return result
        error = response.get("error") or {}
        if error.get("code") == "INVALID_REQUEST":
            raise TranslationInvalidInput(str(error.get("message", "invalid request")))
        raise TranslationInferenceFailed(str(error.get("message", "worker error")))

    async def _call_worker(self, key: str, payload: dict) -> dict:
        if self._shutting_down:
            raise TranslationUnavailable("translation service is shutting down")
        if self._model_key != key or self._proc is None or self._proc.returncode is not None:
            if self._model_key is not None or self._proc is not None:
                await self._stop_worker()
            started = time.perf_counter()
            await self._start_worker(key)
            if self._model_key == key and self._last_load_s is None:
                self._last_load_s = round(time.perf_counter() - started, 3)
        assert self._proc is not None
        message = {"id": new_request_id(), "type": "translate", **payload}
        try:
            return await self._request(self._proc, message, self.config.inference_timeout_s)
        except (TranslationInferenceFailed, TranslationTimeout):
            # Crash recovery: abandon the worker so the next request starts clean.
            await self._stop_worker()
            raise

    # ---------------- public API ----------------
    async def translate(self, text: str, source_language: str,
                        target_language: str, request_id: str) -> dict:
        if self._shutting_down:
            raise TranslationUnavailable("translation service is shutting down")
        if not isinstance(text, str) or not text.strip():
            raise TranslationInvalidInput("text must be non-empty")
        if len(text) > self.config.max_text_chars:
            raise TranslationInvalidInput(
                f"text exceeds {self.config.max_text_chars} characters"
            )
        if source_language != SUPPORTED_SOURCE:
            raise TranslationUnsupportedLanguage(
                f"unsupported source language: {source_language}"
            )
        if target_language not in ENABLED_TARGETS:
            raise TranslationUnsupportedLanguage(
                f"unsupported target language: {target_language}"
            )
        if self.check_readiness:
            readiness = self.status()
            if not (readiness["environment_available"] and readiness["worker_script_available"]
                    and readiness["artifacts_available"]):
                raise TranslationUnavailable(
                    "translation environment or required model artifacts are unavailable"
                )
        try:
            await asyncio.wait_for(self._lock.acquire(), timeout=self.config.queue_wait_s)
        except TimeoutError as exc:
            self._rejected_busy += 1
            raise TranslationBusy("translation service is busy") from exc

        gate = self.heavy_gate
        if gate is not None:
            try:
                await asyncio.wait_for(gate.acquire(), timeout=self.config.queue_wait_s)
            except TimeoutError as exc:
                self._lock.release()
                self._rejected_busy += 1
                raise TranslationBusy("translation service is busy") from exc

        self._live += 1
        try:
            # One deadline for the entire request: chunking, worker switching,
            # worker initialization and every chunk's inference.
            async with asyncio.timeout(self.config.request_timeout_s):
                chunks = chunk_text(text, self.config.chunk_chars, self.config.max_chunks)
                outputs: list[str] = []
                inference_s = 0.0
                model_id = "identity"
                for chunk in chunks:
                    if target_language == SUPPORTED_SOURCE:
                        result = {
                            "translation": chunk, "model_id": "identity",
                            "inference_s": 0.0, "identity": True,
                        }
                    else:
                        key = "indic-en" if target_language == "en" else "indic-indic"
                        result = await self._call_worker(key, {
                            "text": chunk,
                            "source_tag": SOURCE_TAG,
                            "target_tag": TARGET_TAGS[target_language],
                            "target_language": target_language,
                        })
                    translation = result.get("translation")
                    if not isinstance(translation, str) or not translation.strip():
                        raise TranslationMalformedResponse("empty or missing translation for a chunk")
                    outputs.append(translation)
                    inference_s += float(result.get("inference_s", 0.0))
                    model_id = result.get("model_id", model_id)
                return {
                    "translation": "".join(outputs),
                    "source_language": source_language,
                    "target_language": target_language,
                    "request_id": request_id,
                    "model_id": model_id,
                    "inference_s": round(inference_s, 3),
                    "segment_count": len(chunks),
                }
        except TimeoutError as exc:
            await self._stop_worker()
            raise TranslationTimeout("overall translation deadline exceeded") from exc
        except asyncio.CancelledError:
            # Abandoned inference: stop the worker and wait before releasing
            # the concurrency permit. Capacity is never freed while a worker
            # may still be generating.
            await self._stop_worker()
            raise
        finally:
            self._live -= 1
            self._lock.release()
            if gate is not None:
                gate.release()

    async def shutdown(self) -> None:
        self._shutting_down = True
        await self._stop_worker()


__all__ = [
    "TranslationError", "TranslationInvalidInput", "TranslationUnsupportedLanguage",
    "TranslationUnavailable", "TranslationBusy", "TranslationTimeout",
    "TranslationInferenceFailed", "TranslationMalformedResponse",
    "chunk_text", "TranslationService",
]
