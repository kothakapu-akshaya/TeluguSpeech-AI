"""Generic Wav2Vec2 CTC research backend.

Uses only standard Transformers classes (no remote code), loads a verified
safetensors snapshot, and performs deterministic argmax CTC decoding. Frame
counts are reported as frame diagnostics, never as Whisper generated tokens.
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
from teluguspeech.inference import peak_rss_mb


def collapse_ctc_ids(ids: list[int], blank_id: int) -> list[int]:
    """Collapse consecutive repeats and drop blanks in one pass."""
    collapsed: list[int] = []
    previous: int | None = None
    for token_id in ids:
        if token_id != previous and token_id != blank_id:
            collapsed.append(token_id)
        previous = token_id
    return collapsed


class Wav2Vec2CTCBackend:
    """Verified, end-to-end-timed Wav2Vec2 CTC backend for research."""

    family = "wav2vec2_ctc"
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
        self.artifact: VerifiedArtifact | None = None
        self.blank_token_id = 0
        self.word_delimiter = "|"
        self.on_unmapped = "error"
        self.output_classes = 0
        self.processor_load_s = 0.0
        self.model_load_s = 0.0

    @property
    def input_window_s(self) -> float | None:
        # Wav2Vec2 CTC has no fixed 30-second Whisper-style window.
        return None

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
    ) -> Wav2Vec2CTCBackend:
        if backend_cfg.family != "wav2vec2_ctc":
            raise ASRError(f"expected wav2vec2_ctc backend, got {backend_cfg.family!r}")
        runner = cls(model_cfg, inference_cfg, backend_cfg)
        runner._load(cache_dir)
        return runner

    def _load(self, cache_dir: str | None) -> None:
        try:
            import torch
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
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
            self._processor = Wav2Vec2Processor.from_pretrained(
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
                self._model = Wav2Vec2ForCTC.from_pretrained(
                    snapshot, dtype=dtype, local_files_only=True
                )
            except TypeError:
                self._model = Wav2Vec2ForCTC.from_pretrained(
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

        config = self._model.config
        settings = self.backend_cfg.settings
        configured_blank = settings.get("blank_token_id")
        # Do not assume every CTC model uses the same blank id. Prefer an
        # explicit setting, otherwise use the model's declared pad id.
        self.blank_token_id = int(
            configured_blank if configured_blank is not None else getattr(config, "pad_token_id", 0)
        )
        tokenizer = getattr(self._processor, "tokenizer", self._processor)
        self.word_delimiter = str(
            settings.get(
                "word_delimiter",
                getattr(tokenizer, "word_delimiter_token", None) or "|",
            )
        )
        self.on_unmapped = str(settings.get("on_unmapped", "error"))
        self.output_classes = int(getattr(config, "vocab_size", 0))

    def _decode_ids(self, text_ids: list[int]) -> str:
        decoded = self._processor.batch_decode(
            [text_ids], skip_special_tokens=True
        )[0]
        decoded = decoded.strip()
        if self.word_delimiter != " ":
            decoded = decoded.replace(self.word_delimiter, " ").strip()
        return decoded

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> TranscriptionResult:
        if self._model is None:
            raise ASRError("model is not loaded; call Wav2Vec2CTCBackend.load()")
        if sample_rate != self.required_sample_rate:
            raise ASRError(
                f"expected {self.required_sample_rate} Hz audio, got {sample_rate} Hz"
            )
        if samples.ndim != 1 or samples.size == 0:
            raise ASRError(f"expected non-empty 1-D audio, got shape {samples.shape}")
        if samples.size < max(1, sample_rate // 100):
            raise ASRError(
                f"audio too short for CTC feature extraction: {samples.size} samples"
            )

        tokenizer = getattr(self._processor, "tokenizer", self._processor)
        tokenizer_size = len(tokenizer)

        start = time.perf_counter()
        try:
            inputs = self._processor(samples, sampling_rate=sample_rate, return_tensors="pt")
            inputs = {key: value.to(self.model_cfg.device) for key, value in inputs.items()}
            with self._torch.inference_mode():
                logits = self._model(**inputs).logits
            frame_ids = logits.argmax(dim=-1)[0].tolist()
        except ASRError:
            raise
        except Exception as exc:
            raise ASRError(f"CTC inference failed for {self.model_cfg.model_id}: {exc}") from exc
        collapsed = collapse_ctc_ids(frame_ids, self.blank_token_id)

        unmapped = sorted({tok for tok in collapsed if tok >= tokenizer_size})
        if unmapped and self.on_unmapped == "error":
            raise ASRError(
                f"CTC predicted token id(s) {unmapped} outside the tokenizer "
                f"vocabulary (size {tokenizer_size}); configure on_unmapped to "
                "explicitly accept <unk> substitution"
            )
        text_ids = [
            tok if tok < tokenizer_size else getattr(tokenizer, "unk_token_id", 0)
            for tok in collapsed
        ]
        try:
            hypothesis = self._decode_ids(text_ids) if text_ids else ""
        except ASRError:
            raise
        except Exception as exc:
            raise ASRError(f"CTC decoding failed for {self.model_cfg.model_id}: {exc}") from exc
        inference_s = time.perf_counter() - start

        duration_s = samples.size / float(sample_rate)
        diagnostics = {
            "decoder": "ctc_greedy",
            "frame_count": len(frame_ids),
            "blank_token_id": self.blank_token_id,
            "collapsed_token_count": len(collapsed),
            "decoded_token_count": len(text_ids),
            "output_classes": self.output_classes,
            "tokenizer_size": tokenizer_size,
            "word_delimiter": self.word_delimiter,
            "unmapped_token_ids": unmapped,
            "empty": not hypothesis,
            "real_time_factor": round(inference_s / duration_s, 3),
            "peak_rss_mb": round(peak_rss_mb(), 1),
        }
        return TranscriptionResult(
            hypothesis=hypothesis,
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
            "artifact_cache_model_id": self.artifact.cache_model_id,
            "artifact_via_alias": self.artifact.via_alias,
            "supporting_files_sha256": dict(self.artifact.supporting_sha256),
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
            "blank_token_id": self.blank_token_id,
            "word_delimiter": self.word_delimiter,
            "output_classes": self.output_classes,
        }

    def diagnostics(self) -> dict[str, Any]:
        return {
            "decoder": "ctc_greedy",
            "blank_token_id": self.blank_token_id,
            "word_delimiter": self.word_delimiter,
            "output_classes": self.output_classes,
        }

    def close(self) -> None:
        self._model = None
        self._processor = None
        self._torch = None
        gc.collect()
