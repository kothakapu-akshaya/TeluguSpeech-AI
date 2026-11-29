"""Pinned CPU inference for the Telugu Whisper baseline.

Verified compatibility notes for the pinned checkpoint (Transformers 5.5):
* ``generate(language=..., task=...)`` fails because the checkpoint's
  ``generation_config.json`` predates ``lang_to_id``. Use the decoder prompt
  ids from the processor and pass them as ``forced_decoder_ids``.
* The shipped config sets ``use_cache=false``; re-enable it, otherwise CPU
  decoding is several times slower.
* Telugu text costs roughly two tokens per character with this tokenizer, so
  a low ``max_new_tokens`` silently truncates output. Truncation is detected
  and surfaced, never silently accepted.
"""

from __future__ import annotations

import resource
import time
from typing import Any

import numpy as np

from teluguspeech.config import InferenceConfig, ModelConfig

WHISPER_INPUT_WINDOW_SECONDS = 30.0


class InferenceError(RuntimeError):
    """Raised when the model cannot be loaded or inference is misconfigured."""


def detect_truncation(
    token_ids: list[int],
    max_new_tokens: int,
    prompt_ids: list[int] | None = None,
) -> bool:
    """Return True when generation stopped because it hit the token cap.

    Some Transformers versions include the decoder prompt in the returned
    sequence and some strip it. Strip it when present, then compare the number
    of newly generated tokens with the configured cap.
    """
    ids = list(token_ids)
    if prompt_ids:
        prompt = list(prompt_ids)
        if len(ids) >= len(prompt) and ids[: len(prompt)] == prompt:
            ids = ids[len(prompt) :]
    return len(ids) >= max_new_tokens


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class BaselineASR:
    """Thin wrapper around the pinned Hugging Face checkpoint."""

    def __init__(self, model_cfg: ModelConfig, inference_cfg: InferenceConfig) -> None:
        self.model_cfg = model_cfg
        self.inference_cfg = inference_cfg
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._prompt_ids: list[int] = []
        self.processor_load_s = 0.0
        self.model_load_s = 0.0

    @classmethod
    def load(cls, model_cfg: ModelConfig, inference_cfg: InferenceConfig) -> BaselineASR:
        runner = cls(model_cfg, inference_cfg)
        runner._load()
        return runner

    def _load(self) -> None:
        try:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
        except Exception as exc:  # pragma: no cover - environment failure
            raise InferenceError(f"torch/transformers are required: {exc}") from exc

        if self.model_cfg.device.startswith("cuda") and not torch.cuda.is_available():
            raise InferenceError("device requests CUDA but torch.cuda.is_available() is False")

        dtype = getattr(torch, self.model_cfg.dtype)
        self._torch = torch

        start = time.perf_counter()
        try:
            self._processor = WhisperProcessor.from_pretrained(
                self.model_cfg.model_id,
                revision=self.model_cfg.revision,
                local_files_only=self.model_cfg.local_files_only,
            )
        except Exception as exc:
            raise InferenceError(
                f"could not load processor for {self.model_cfg.model_id}: {exc}"
            ) from exc
        self.processor_load_s = time.perf_counter() - start

        start = time.perf_counter()
        try:
            try:
                self._model = WhisperForConditionalGeneration.from_pretrained(
                    self.model_cfg.model_id,
                    revision=self.model_cfg.revision,
                    dtype=dtype,
                    local_files_only=self.model_cfg.local_files_only,
                )
            except TypeError:
                # Transformers < 4.56 spelling of the same argument.
                self._model = WhisperForConditionalGeneration.from_pretrained(
                    self.model_cfg.model_id,
                    revision=self.model_cfg.revision,
                    torch_dtype=dtype,
                    local_files_only=self.model_cfg.local_files_only,
                )
        except Exception as exc:
            raise InferenceError(
                f"could not load model {self.model_cfg.model_id}: {exc}"
            ) from exc
        self._model.to(self.model_cfg.device)
        self._model.eval()
        self.model_load_s = time.perf_counter() - start

        forced = self._processor.get_decoder_prompt_ids(
            language=self.inference_cfg.language,
            task=self.inference_cfg.task,
        )
        # Keep the old, verified code path: language/task kwargs are broken for
        # this checkpoint under Transformers 5.5, while forced_decoder_ids works.
        self._model.generation_config.forced_decoder_ids = forced
        self._model.generation_config.language = None
        self._model.generation_config.task = None
        self._model.generation_config.suppress_tokens = []
        self._model.generation_config.use_cache = bool(self.inference_cfg.use_cache)

        decoder_start = getattr(self._model.generation_config, "decoder_start_token_id", None)
        prompt = [decoder_start] if decoder_start is not None else []
        self._prompt_ids = prompt + [token for _, token in forced]

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> dict[str, Any]:
        if self._model is None:
            raise InferenceError("model is not loaded; call BaselineASR.load()")
        if sample_rate != self.inference_cfg.target_sample_rate:
            raise InferenceError(
                f"expected {self.inference_cfg.target_sample_rate} Hz audio, got {sample_rate} Hz"
            )
        if samples.ndim != 1 or samples.size == 0:
            raise InferenceError(f"expected non-empty 1-D audio, got shape {samples.shape}")

        start = time.perf_counter()
        inputs = self._processor(
            samples,
            sampling_rate=sample_rate,
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(self.model_cfg.device)
        with self._torch.inference_mode():
            generated = self._model.generate(
                input_features,
                max_new_tokens=self.inference_cfg.max_new_tokens,
                num_beams=self.inference_cfg.num_beams,
                do_sample=False,
                use_cache=bool(self.inference_cfg.use_cache),
            )
        inference_s = time.perf_counter() - start

        token_ids = generated[0].tolist()
        truncated = detect_truncation(
            token_ids,
            self.inference_cfg.max_new_tokens,
            self._prompt_ids,
        )
        text = self._processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        duration_s = samples.size / float(sample_rate)

        return {
            "hypothesis": text,
            "generated_tokens": len(token_ids),
            "truncated": truncated,
            "inference_s": round(float(inference_s), 3),
            "audio_duration_s": round(float(duration_s), 3),
            "real_time_factor": round(float(inference_s) / duration_s, 3),
            "peak_rss_mb": round(peak_rss_mb(), 1),
        }

    def metadata(self) -> dict[str, Any]:
        if self._model is None:
            raise InferenceError("model is not loaded")
        return {
            "model_id": self.model_cfg.model_id,
            "model_revision": self.model_cfg.revision,
            "device": self.model_cfg.device,
            "dtype": self.model_cfg.dtype,
            "torch_version": getattr(self._torch, "__version__", None),
            "torch_threads": int(self._torch.get_num_threads()),
            "parameter_count": int(sum(p.numel() for p in self._model.parameters())),
            "processor_load_s": round(self.processor_load_s, 3),
            "model_load_s": round(self.model_load_s, 3),
            "language": self.inference_cfg.language,
            "task": self.inference_cfg.task,
            "num_beams": self.inference_cfg.num_beams,
            "max_new_tokens": self.inference_cfg.max_new_tokens,
            "use_cache": self.inference_cfg.use_cache,
            "forced_decoder_ids": [list(pair) for pair in (
                self._model.generation_config.forced_decoder_ids or []
            )],
            "sample_rate": self.inference_cfg.target_sample_rate,
        }
