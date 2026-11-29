"""Transcription service: model ownership, concurrency, timeouts, cancellation."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from teluguspeech.audio import load_audio
from teluguspeech.correction import correct_text

from .longform import transcribe_longform

log = logging.getLogger("teluguspeech.web.service")


class TranscriptionService:
    def __init__(
        self,
        asr,
        max_concurrent: int = 1,
        queue_wait_s: float = 5.0,
        decode_timeout_s: float = 30.0,
        inference_timeout_for: Callable[[float], float] | None = None,
        max_duration_s: float = 300.0,
        heavy_gate: asyncio.Semaphore | None = None,
    ):
        self.heavy_gate = heavy_gate
        self.asr = asr
        self.max_concurrent = max_concurrent
        self.queue_wait_s = queue_wait_s
        self.decode_timeout_s = decode_timeout_s
        self.inference_timeout_for = inference_timeout_for or (lambda d: 60.0)
        self.max_duration_s = max_duration_s

        self._sem = asyncio.Semaphore(max_concurrent)
        # Dedicated single-owner executor; lifetime explicit and observable.
        self._executor = ThreadPoolExecutor(
            max_workers=max_concurrent, thread_name_prefix="asr"
        )
        self._live: set = set()
        self._rejected_busy = 0
        self._shutting_down = False

    @property
    def inflight(self) -> int:
        return len(self._live)

    @property
    def rejected_busy(self) -> int:
        return self._rejected_busy

    async def transcribe_upload(self, tmp_path: str, filename: str, request_id: str) -> dict:
        if self._shutting_down:
            raise ModelUnavailableError("service is shutting down")
        # --- bounded queue / acquire ---
        try:
            await asyncio.wait_for(self._sem.acquire(), timeout=self.queue_wait_s)
        except TimeoutError as exc:
            self._rejected_busy += 1
            raise BusyError() from exc

        # Shared CPU gate: translation and ASR never run heavy inference at once.
        gate = self.heavy_gate
        if gate is not None:
            try:
                await asyncio.wait_for(gate.acquire(), timeout=self.queue_wait_s)
            except TimeoutError as exc:
                self._sem.release()
                self._rejected_busy += 1
                raise BusyError() from exc

        # We own the permit. Transfer ownership to the worker only after
        # successful submission; on submission failure we release it ourselves.
        fut = None
        loop = asyncio.get_running_loop()
        # Set on client cancellation so the worker can stop between segments.
        cancel_event = threading.Event()
        try:
            ctx = {
                "tmp_path": tmp_path,
                "filename": filename,
                "request_id": request_id,
                "decode_timeout_s": self.decode_timeout_s,
                "max_duration_s": self.max_duration_s,
                "inference_timeout_for": self.inference_timeout_for,
                "loop": loop,
                "cancel_event": cancel_event,
            }
            fut = loop.run_in_executor(self._executor, self._worker_and_release, ctx)
        except BaseException as exc:  # noqa: BLE001
            # Submission failed before any thread started: we still own it.
            if gate is not None:
                gate.release()
            self._sem.release()
            raise ModelUnavailableError("could not submit inference task") from exc

        self._live.add(fut)

        def _worker_done(future):
            self._live.discard(future)
            if not future.cancelled():
                future.exception()

        fut.add_done_callback(_worker_done)
        if gate is not None:
            # Hold the shared gate until the worker actually finishes, even if
            # the client disconnects and the future is abandoned.
            def _release_gate(_future, gate=gate, loop=loop):
                loop.call_soon_threadsafe(gate.release)

            fut.add_done_callback(_release_gate)

        try:
            result = await asyncio.shield(fut)
            return result
        except asyncio.CancelledError:
            # Client disconnected: signal the worker so it stops between
            # segments; the permit stays with the worker until it returns.
            cancel_event.set()
            log.warning("request %s cancelled by client; stopping between segments", request_id)
            raise
        except Exception:  # noqa: BLE001
            raise
        # Note: no outer wait_for safety net that could race the worker's own
        # deadline. The worker enforces the authoritative timeout.

    def _worker_and_release(self, ctx: dict) -> dict:
        started = time.perf_counter()
        rid = ctx["request_id"]
        try:
            # --- decode with deadline ---
            decode_deadline = time.monotonic() + ctx["decode_timeout_s"]
            try:
                audio = load_audio(ctx["tmp_path"], target_sr=16000)
            except Exception as exc:  # noqa: BLE001
                raise DecodeFailedError(str(exc)) from exc
            if time.monotonic() > decode_deadline:
                raise TimeoutExpiredError()

            if audio.duration_s > ctx["max_duration_s"]:
                raise TooLongError(
                    f"audio duration {audio.duration_s:.1f}s exceeds {ctx['max_duration_s']:.0f}s"
                )

            inference_timeout = ctx["inference_timeout_for"](audio.duration_s)
            inf_deadline = time.monotonic() + inference_timeout
            cancel_event = ctx.get("cancel_event")

            def should_stop() -> bool:
                # Checked between long-audio segments for cooperative
                # cancellation and the authoritative bounded runtime deadline.
                if cancel_event is not None and cancel_event.is_set():
                    return True
                return time.monotonic() > inf_deadline

            try:
                result = transcribe_longform(
                    self.asr,
                    audio.samples,
                    audio.sample_rate,
                    target_sample_rate=audio.sample_rate,
                    stop_check=should_stop,
                )
            except Exception as exc:  # noqa: BLE001
                raise InferenceFailedError(str(exc)) from exc
            if time.monotonic() > inf_deadline:
                raise TimeoutExpiredError()

            # Formatting normalization only. The raw ASR hypothesis is kept
            # unchanged in "transcript"; the whitespace-collapsed copy is
            # provided separately. No lexical, spelling, transliteration or
            # grammatical changes are performed.
            raw_transcript = result["hypothesis"]
            normalized_transcript, _edits = correct_text(raw_transcript)

            elapsed = time.perf_counter() - started
            return {
                "transcript": raw_transcript,
                "normalized_transcript": normalized_transcript,
                "audio_duration_s": result["audio_duration_s"],
                "processing_time_s": round(float(elapsed), 3),
                "inference_s": result["inference_s"],
                "real_time_factor": result["real_time_factor"],
                "truncated": result["truncated"],
                "generated_tokens": result["generated_tokens"],
                "original_sample_rate": audio.original_sample_rate,
                "original_channels": audio.original_channels,
                "resampled": audio.resampled,
                "segment_count": int(result.get("segment_count", 1)),
                "filename": ctx["filename"],
                "request_id": rid,
            }
        finally:
            # Release is owned by the worker, always, exactly once, and always
            # through the event loop that owns the semaphore (thread-safe).
            loop = ctx.get("loop")
            if loop is not None:
                loop.call_soon_threadsafe(self._sem.release)
            else:
                import contextlib

                with contextlib.suppress(RuntimeError):
                    self._sem.release()

    async def shutdown(self):
        # Stop accepting new work; do not terminate running threads (unsafe).
        self._shutting_down = True
        log.info("shutdown requested; inflight=%d", self.inflight)
        # Best-effort: cancel not-yet-started futures; do not block on
        # in-flight threads, which may run until their timeout.
        self._executor.shutdown(wait=False, cancel_futures=True)


# ---- typed errors ----

class BusyError(Exception):
    pass


class ModelUnavailableError(Exception):
    pass


class TimeoutExpiredError(Exception):
    pass


class DecodeFailedError(Exception):
    pass


class TooLongError(Exception):
    pass


class InferenceFailedError(Exception):
    pass
