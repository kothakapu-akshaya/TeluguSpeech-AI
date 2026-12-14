"""Whisper research backend with explicit artifact verification.

This backend is opt-in. The production ``teluguspeech.inference.BaselineASR``
path is untouched and remains the default. Research runs load a verified
snapshot directory with ``local_files_only=True`` and record the effective
language/task mechanism in their diagnostics.

Timing uses the end-to-end boundary (feature extraction, generation and
decoding to text), which differs from the legacy baseline timer that stops
before ``batch_decode``.
"""

from __future__ import annotations

import gc
import time
from typing import Any

import numpy as np

from teluguspeech.asr.artifacts import VerifiedArtifact, verify_artifact
from teluguspeech.asr.base import TIMING_METHOD_E2E, ASRError, TranscriptionResult
from teluguspeech.asr.threading import read_thread_settings
from teluguspeech.config import BackendConfig, InferenceConfig, ModelConfig
from teluguspeech.inference import detect_truncation, peak_rss_mb

WHISPER_INPUT_WINDOW_SECONDS = 30.0


class WhisperResearchBackend:
    """Verified, end-to-end-timed Whisper backend for controlled research."""

    family = "whisper"
    timing_method = TIMING_METHOD_E2E

    def __init__(
        self,
        model_cfg: ModelConfig,
        inference_cfg: InferenceConfig,
        backend_cfg: BackendConfig,
    ) -> None:
        self.model_cfg = model_cfg
        self.inference_cfg = inference_cfg
        self.backend_cfg = backend_cfg
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._prompt_ids: list[int] = []
        self._forced_ids: list[list[int]] = []
        self.artifact: VerifiedArtifact | None = None
        self.adapter_info: dict[str, Any] = {"adapter": None, "mode": "default"}
        self.processor_load_s = 0.0
        self.model_load_s = 0.0

    @property
    def input_window_s(self) -> float | None:
        return WHISPER_INPUT_WINDOW_SECONDS

    @property
    def required_sample_rate(self) -> int:
        return self.inference_cfg.target_sample_rate

    @classmethod
    def load(
        cls,
        model_cfg: ModelConfig,
        inference_cfg: InferenceConfig,
        backend_cfg: BackendConfig,
        *,
        cache_dir: str | None = None,
    ) -> WhisperResearchBackend:
        if backend_cfg.family != "whisper":
            raise ASRError(f"expected whisper backend, got {backend_cfg.family!r}")
        runner = cls(model_cfg, inference_cfg, backend_cfg)
        runner._load(cache_dir)
        return runner

    def _load(self, cache_dir: str | None) -> None:
        try:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
        except Exception as exc:  # pragma: no cover - environment failure
            raise ASRError(f"torch/transformers are required: {exc}") from exc

        if self.model_cfg.device.startswith("cuda") and not torch.cuda.is_available():
            raise ASRError("device requests CUDA but torch.cuda.is_available() is False")

        self.artifact = verify_artifact(
            self.model_cfg.model_id,
            self.model_cfg.revision,
            self.backend_cfg.artifact,
            cache_dir=cache_dir,
        )
        snapshot = str(self.artifact.snapshot_dir)
        dtype = getattr(torch, self.model_cfg.dtype)
        self._torch = torch

        start = time.perf_counter()
        try:
            self._processor = WhisperProcessor.from_pretrained(
                snapshot, local_files_only=True
            )
        except Exception as exc:
            raise ASRError(
                f"could not load processor from verified snapshot for "
                f"{self.model_cfg.model_id}: {exc}"
            ) from exc
        self.processor_load_s = time.perf_counter() - start

        start = time.perf_counter()
        try:
            try:
                self._model = WhisperForConditionalGeneration.from_pretrained(
                    snapshot, dtype=dtype, local_files_only=True
                )
            except TypeError:
                self._model = WhisperForConditionalGeneration.from_pretrained(
                    snapshot, torch_dtype=dtype, local_files_only=True
                )
        except Exception as exc:
            raise ASRError(
                f"could not load model from verified snapshot for "
                f"{self.model_cfg.model_id}: {exc}"
            ) from exc
        self._model.to(self.model_cfg.device)
        self._model.eval()
        self.model_load_s = time.perf_counter() - start

        style = self.backend_cfg.settings.get("prompt_style", "forced_ids")
        forced = [
            (int(pos), int(tok))
            for pos, tok in self._processor.get_decoder_prompt_ids(
                language=self.inference_cfg.language,
                task=self.inference_cfg.task,
            )
        ]
        if style == "forced_ids":
            # Verified legacy mechanism: this checkpoint family predates the
            # alternative language/task generation kwargs.
            self._forced_ids = [[pos, tok] for pos, tok in forced]
            self._model.generation_config.forced_decoder_ids = self._forced_ids
            self._model.generation_config.language = None
            self._model.generation_config.task = None
            self._model.generation_config.suppress_tokens = []
        else:
            # Newer Whispers may prefer explicit language/task kwargs.
            self._model.generation_config.forced_decoder_ids = None
            self._forced_ids = []

        self._model.generation_config.use_cache = bool(self.inference_cfg.use_cache)
        decoder_start = getattr(self._model.generation_config, "decoder_start_token_id", None)
        prompt = [decoder_start] if decoder_start is not None else []
        self._prompt_ids = prompt + [int(tok) for _, tok in forced]

        # Opt-in only: no adapter is loaded unless the environment variable is
        # set. The adapter manifest and weight hash are verified first.
        from teluguspeech.asr.adapter import AdapterError, apply_configured_adapter

        try:
            apply_configured_adapter(self)
        except AdapterError as exc:
            raise ASRError(f"adapter integration failed: {exc}") from exc

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> TranscriptionResult:
        if self._model is None:
            raise ASRError("model is not loaded; call WhisperResearchBackend.load()")
        if sample_rate != self.required_sample_rate:
            raise ASRError(
                f"expected {self.required_sample_rate} Hz audio, got {sample_rate} Hz"
            )
        if samples.ndim != 1 or samples.size == 0:
            raise ASRError(f"expected non-empty 1-D audio, got shape {samples.shape}")

        style = self.backend_cfg.settings.get("prompt_style", "forced_ids")
        start = time.perf_counter()
        inputs = self._processor(samples, sampling_rate=sample_rate, return_tensors="pt")
        features = inputs.input_features.to(self.model_cfg.device)
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": self.inference_cfg.max_new_tokens,
            "num_beams": self.inference_cfg.num_beams,
            "do_sample": False,
            "use_cache": bool(self.inference_cfg.use_cache),
        }
        if style == "language_task":
            generate_kwargs["language"] = self.inference_cfg.language
            generate_kwargs["task"] = self.inference_cfg.task
        with self._torch.inference_mode():
            generated = self._model.generate(features, **generate_kwargs)
        token_ids = generated[0].tolist()
        text = self._processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        inference_s = time.perf_counter() - start

        truncated = detect_truncation(
            token_ids, self.inference_cfg.max_new_tokens, self._prompt_ids
        )
        duration_s = samples.size / float(sample_rate)
        diagnostics = {
            "decoder": "whisper_greedy",
            "decoding": "greedy",
            "prompt_style": style,
            "generated_tokens": len(token_ids),
            "max_new_tokens": self.inference_cfg.max_new_tokens,
            "truncated": truncated,
            "language": self.inference_cfg.language,
            "task": self.inference_cfg.task,
            "num_beams": self.inference_cfg.num_beams,
            "use_cache": bool(self.inference_cfg.use_cache),
            "forced_decoder_ids": self._forced_ids,
            "prompt_ids": list(self._prompt_ids),
            "real_time_factor": round(inference_s / duration_s, 3),
            "peak_rss_mb": round(peak_rss_mb(), 1),
        }
        return TranscriptionResult(
            hypothesis=text,
            inference_s=inference_s,
            audio_duration_s=duration_s,
            diagnostics=diagnostics,
        )

    def metadata(self) -> dict[str, Any]:
        if self._model is None or self.artifact is None:
            raise ASRError("model is not loaded")
        threads = read_thread_settings(self._torch)
        return {
            "family": self.family,
            "model_id": self.model_cfg.model_id,
            "model_revision": self.model_cfg.revision,
            "artifact_file": self.backend_cfg.artifact.filename,
            "artifact_sha256": self.artifact.sha256,
            "artifact_size": self.artifact.size,
            "artifact_format": self.backend_cfg.artifact.format,
            "timing_method": self.timing_method,
            "device": self.model_cfg.device,
            "dtype": self.model_cfg.dtype,
            "torch_version": getattr(self._torch, "__version__", None),
            "torch_threads": threads.intra_op,
            "torch_intra_op_threads": threads.intra_op,
            "torch_inter_op_threads": threads.inter_op,
            "parameter_count": int(sum(p.numel() for p in self._model.parameters())),
            "processor_load_s": round(self.processor_load_s, 3),
            "model_load_s": round(self.model_load_s, 3),
            "sample_rate": self.required_sample_rate,
            "input_window_s": self.input_window_s,
            "adapter": dict(self.adapter_info),
        }

    def diagnostics(self) -> dict[str, Any]:
        return {
            "decoder": "whisper_greedy",
            "prompt_style": self.backend_cfg.settings.get("prompt_style", "forced_ids"),
            "forced_decoder_ids": self._forced_ids,
            "max_new_tokens": self.inference_cfg.max_new_tokens,
        }

    def close(self) -> None:
        self._model = None
        self._processor = None
        self._torch = None
        gc.collect()
