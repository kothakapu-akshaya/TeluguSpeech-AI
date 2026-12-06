"""Manifest-driven baseline prediction.

The predictor receives a manifest and an audio root only. It never opens a
references file; references are joined later by :mod:`teluguspeech.score`.
Predictions are written incrementally so an interrupted CPU run can resume.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from teluguspeech.asr.base import (
    TIMING_METHOD_E2E,
    TIMING_METHOD_LEGACY,
    ASRError,
    TranscriptionResult,
)
from teluguspeech.asr.registry import build_backend, input_window_s
from teluguspeech.audio import AudioError, load_audio
from teluguspeech.config import RunConfig
from teluguspeech.inference import (
    WHISPER_INPUT_WINDOW_SECONDS,
    BaselineASR,
    InferenceError,
    peak_rss_mb,
)
from teluguspeech.io_utils import (
    ensure_dir,
    read_jsonl,
    sha256_file,
    utc_now_iso,
    write_json,
)
from teluguspeech.manifest import (
    ManifestRecord,
    load_manifest,
    manifest_summary,
    missing_audio,
)

SCHEMA_VERSION = 1


class PredictError(RuntimeError):
    """Raised when a prediction run cannot proceed or must fail loudly."""


class TruncationError(PredictError):
    """Raised when on_truncation='error' and at least one output hit the cap."""


def run_predict(
    config: RunConfig,
    manifest_path: str | Path,
    data_root: str | Path,
    out_dir: str | Path,
    *,
    limit: int | None = None,
    resume: bool = False,
    allow_download: bool = False,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    data_root = Path(data_root)
    out_dir = Path(out_dir)
    predictions_path = out_dir / "predictions.jsonl"
    meta_path = out_dir / "run_meta.json"
    summary_path = out_dir / "run_summary.json"

    effective = (
        replace(config, model=replace(config.model, local_files_only=False))
        if allow_download
        else config
    )
    if allow_download and effective.backend is not None:
        raise PredictError(
            "--allow-download applies only to the legacy Whisper path; research "
            "backends require a locally acquired, explicitly verified artifact"
        )
    input_window = (
        WHISPER_INPUT_WINDOW_SECONDS
        if effective.backend is None
        else input_window_s(effective.backend)
    )

    records = load_manifest(manifest_path)
    missing = missing_audio(records, data_root)
    if missing:
        preview = ", ".join(missing[:5])
        raise PredictError(
            f"{len(missing)} manifest audio file(s) missing under {data_root}: {preview}"
            + (" ..." if len(missing) > 5 else "")
        )
    if limit is not None:
        if limit <= 0:
            raise PredictError("--limit must be positive")
        records = records[:limit]
    if input_window is not None:
        long_records = [
            record for record in records if record.duration_s > input_window
        ]
        if long_records:
            raise PredictError(
                f"{len(long_records)} selected manifest audio item(s) exceed the "
                f"{input_window:g}-second {effective.backend.family if effective.backend else 'Whisper'} "
                "input window; the evaluation CLI rejects long audio rather than "
                "silently truncating it"
            )

    out_dir = ensure_dir(out_dir)

    manifest_sha = sha256_file(manifest_path)
    fingerprint = effective.fingerprint()

    completed: dict[str, dict[str, Any]] = {}
    existing_meta: dict[str, Any] | None = None
    if predictions_path.exists():
        if not resume:
            raise PredictError(
                f"{predictions_path} already exists; pass --resume to continue it "
                "or choose a new --out directory"
            )
        existing_meta = _read_meta(meta_path)
        check_resume_meta(existing_meta, fingerprint, manifest_sha, effective)
        for record in read_jsonl(predictions_path):
            utt_id = str(record["utt_id"])
            if utt_id in completed:
                raise PredictError(
                    f"cannot resume: duplicate utt_id {utt_id!r} in {predictions_path}"
                )
            completed[utt_id] = record
    elif meta_path.exists():
        raise PredictError(f"{meta_path} exists without predictions; choose a new --out directory")

    pending = [record for record in records if record.utt_id not in completed]
    recorded_peak_rss_mb = max(
        (float(record.get("peak_rss_mb", 0.0)) for record in completed.values()),
        default=0.0,
    )
    total_audio_s = sum(record.duration_s for record in records)
    meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at": (
            existing_meta.get("created_at") if existing_meta else utc_now_iso()
        )
        or utc_now_iso(),
        "updated_at": utc_now_iso(),
        "status": "running",
        "config_fingerprint": fingerprint,
        "run_config": effective.to_dict(),
        "download_override": bool(allow_download),
        "manifest": {
            "path": str(manifest_path),
            "sha256": manifest_sha,
            "summary": manifest_summary(records),
        },
        "data_root": str(data_root),
        "predictions_file": predictions_path.name,
        "truncation_policy": effective.inference.on_truncation,
    }
    write_json(meta_path, meta)

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "running",
        "utterances_in_manifest": len(records),
        "utterances_completed_before_run": len(completed),
        "utterances_completed_this_run": 0,
        "total_audio_s": round(total_audio_s, 3),
        "total_inference_s": round(
            sum(float(record.get("inference_s", 0.0)) for record in completed.values()), 3
        ),
        "truncated_utt_ids": [
            utt_id for utt_id, record in completed.items() if record.get("truncated")
        ],
        "peak_rss_mb": round(recorded_peak_rss_mb, 1),
    }

    if not pending:
        summary["status"] = "completed"
        write_json(summary_path, summary)
        meta["status"] = "completed"
        meta["updated_at"] = utc_now_iso()
        write_json(meta_path, meta)
        return summary

    runner = (
        BaselineASR.load(effective.model, effective.inference)
        if effective.backend is None
        else build_backend(effective.model, effective.inference, effective.backend)
    )
    meta["model"] = runner.metadata()
    if effective.backend is not None:
        meta["backend"] = effective.backend.to_dict()
        meta["timing_method"] = runner.timing_method
    write_json(meta_path, meta)

    truncated: list[str] = list(summary["truncated_utt_ids"])
    completed_this_run = 0
    run_inference_s = 0.0
    try:
        with predictions_path.open("a", encoding="utf-8") as handle:
            for index, record in enumerate(pending, start=1):
                prediction = _predict_one(
                    runner, record, data_root, fingerprint, input_window
                )
                handle.write(json.dumps(prediction, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
                completed_this_run += 1
                run_inference_s += float(prediction["inference_s"])
                if prediction["truncated"]:
                    truncated.append(record.utt_id)
                print(
                    f"[{index}/{len(pending)}] {record.utt_id} "
                    f"{prediction['audio_duration_s']:.2f}s -> "
                    f"{prediction['inference_s']:.2f}s "
                    f"(RTF {prediction['real_time_factor']:.2f})"
                    + (" [TRUNCATED]" if prediction["truncated"] else ""),
                    flush=True,
                )
    except (AudioError, InferenceError, ASRError) as exc:
        summary["status"] = "failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["utterances_completed_this_run"] = completed_this_run
        summary["truncated_utt_ids"] = truncated
        summary["total_inference_s"] = round(
            summary["total_inference_s"] + run_inference_s, 3
        )
        summary["peak_rss_mb"] = round(max(recorded_peak_rss_mb, peak_rss_mb()), 1)
        write_json(summary_path, summary)
        meta["status"] = "failed"
        meta["updated_at"] = utc_now_iso()
        write_json(meta_path, meta)
        raise PredictError(str(exc)) from exc

    summary.update(
        {
            "utterances_completed_this_run": completed_this_run,
            "truncated_utt_ids": truncated,
            "total_inference_s": round(summary["total_inference_s"] + run_inference_s, 3),
            "peak_rss_mb": round(max(recorded_peak_rss_mb, peak_rss_mb()), 1),
        }
    )
    summary["status"] = "truncated" if truncated else "completed"
    write_json(summary_path, summary)

    meta["status"] = summary["status"]
    meta["updated_at"] = utc_now_iso()
    write_json(meta_path, meta)

    if truncated and effective.inference.on_truncation == "error":
        raise TruncationError(
            f"{len(truncated)} prediction(s) hit max_new_tokens="
            f"{effective.inference.max_new_tokens}: {', '.join(truncated[:5])}"
            + (" ..." if len(truncated) > 5 else "")
            + ". Increase max_new_tokens or set on_truncation='mark'."
        )
    return summary


def _predict_one(
    runner: Any,
    record: ManifestRecord,
    data_root: Path,
    fingerprint: str,
    input_window: float | None = WHISPER_INPUT_WINDOW_SECONDS,
) -> dict[str, Any]:
    audio = load_audio(
        record.audio_file(data_root),
        target_sr=runner.inference_cfg.target_sample_rate,
    )
    if input_window is not None and audio.samples.size > int(input_window * audio.sample_rate):
        if getattr(runner, "family", None) is None:
            raise InferenceError(
                f"audio exceeds Whisper's {input_window:g}-second input window"
            )
        raise ASRError(f"audio exceeds the {input_window:g}-second input window")
    result = runner.transcribe(audio.samples, audio.sample_rate)

    if isinstance(result, TranscriptionResult):
        return _research_prediction(runner, record, audio, result, fingerprint)

    # Legacy BaselineASR path: preserve the historical prediction schema.
    return {
        "schema_version": SCHEMA_VERSION,
        "utt_id": record.utt_id,
        "audio_path": record.audio_path,
        "hypothesis": result["hypothesis"],
        "model_id": runner.model_cfg.model_id,
        "model_revision": runner.model_cfg.revision,
        "config_fingerprint": fingerprint,
        "dataset": record.dataset,
        "dataset_config": record.config,
        "split": record.split,
        "speaker_id": record.speaker_id,
        "language": runner.inference_cfg.language,
        "task": runner.inference_cfg.task,
        "num_beams": runner.inference_cfg.num_beams,
        "max_new_tokens": runner.inference_cfg.max_new_tokens,
        "use_cache": runner.inference_cfg.use_cache,
        "audio_duration_s": result["audio_duration_s"],
        "audio_original_sample_rate": audio.original_sample_rate,
        "audio_original_channels": audio.original_channels,
        "resampled": audio.resampled,
        "inference_s": result["inference_s"],
        "real_time_factor": result["real_time_factor"],
        "generated_tokens": result["generated_tokens"],
        "truncated": result["truncated"],
        "peak_rss_mb": result["peak_rss_mb"],
        "created_at": utc_now_iso(),
    }


def _research_prediction(
    runner: Any,
    record: ManifestRecord,
    audio: Any,
    result: TranscriptionResult,
    fingerprint: str,
) -> dict[str, Any]:
    diagnostics = dict(result.diagnostics)
    is_whisper = runner.family == "whisper"
    duration_s = float(result.audio_duration_s)
    inference_s = float(result.inference_s)
    hypothesis = result.hypothesis
    return {
        "schema_version": SCHEMA_VERSION,
        "utt_id": record.utt_id,
        "audio_path": record.audio_path,
        "hypothesis": hypothesis,
        "model_id": runner.model_cfg.model_id,
        "model_revision": runner.model_cfg.revision,
        "config_fingerprint": fingerprint,
        "dataset": record.dataset,
        "dataset_config": record.config,
        "split": record.split,
        "speaker_id": record.speaker_id,
        "language": runner.inference_cfg.language if is_whisper else None,
        "task": runner.inference_cfg.task if is_whisper else None,
        "num_beams": runner.inference_cfg.num_beams if is_whisper else None,
        "max_new_tokens": runner.inference_cfg.max_new_tokens if is_whisper else None,
        "use_cache": runner.inference_cfg.use_cache if is_whisper else None,
        "audio_duration_s": round(duration_s, 3),
        "audio_original_sample_rate": audio.original_sample_rate,
        "audio_original_channels": audio.original_channels,
        "resampled": audio.resampled,
        "inference_s": round(inference_s, 3),
        "real_time_factor": round(inference_s / duration_s, 3),
        "generated_tokens": diagnostics.get("generated_tokens"),
        "truncated": bool(diagnostics.get("truncated", False)),
        "peak_rss_mb": diagnostics.get("peak_rss_mb"),
        "asr_family": runner.family,
        "decoder": diagnostics.get("decoder"),
        "timing_method": runner.timing_method,
        "artifact": {
            "filename": runner.backend_cfg.artifact.filename,
            "sha256": runner.backend_cfg.artifact.sha256,
            "size": runner.backend_cfg.artifact.size,
        },
        "backend_diagnostics": diagnostics,
        "status": "ok" if hypothesis else "empty",
        "created_at": utc_now_iso(),
    }


def check_resume_meta(
    existing_meta: dict[str, Any],
    fingerprint: str,
    manifest_sha: str,
    config: RunConfig | None = None,
) -> None:
    """Refuse to resume unless the run identity matches exactly.

    The identity covers the configuration fingerprint, manifest, model ID,
    pinned revision, backend artifact contract and timing boundary. A missing
    or unrecognized identity field fails closed rather than being ignored.
    """
    schema = existing_meta.get("schema_version")
    if schema is not None and schema != SCHEMA_VERSION:
        raise PredictError(
            f"cannot resume: unsupported run schema_version {schema!r}"
        )
    if existing_meta.get("config_fingerprint") != fingerprint:
        raise PredictError("cannot resume: run configuration differs from existing run")
    recorded_manifest = existing_meta.get("manifest")
    recorded_sha = (
        recorded_manifest.get("sha256") if isinstance(recorded_manifest, dict) else None
    )
    if recorded_sha != manifest_sha:
        raise PredictError("cannot resume: manifest differs from existing run")
    if config is None:
        return
    run_config = existing_meta.get("run_config")
    if not isinstance(run_config, dict):
        raise PredictError("cannot resume: existing run has no run configuration record")
    recorded_model = run_config.get("model")
    if not isinstance(recorded_model, dict):
        raise PredictError("cannot resume: existing run has no model identity record")
    if recorded_model.get("model_id") != config.model.model_id:
        raise PredictError("cannot resume: model differs from existing run")
    if recorded_model.get("revision") != config.model.revision:
        raise PredictError("cannot resume: model revision differs from existing run")
    recorded_backend = run_config.get("backend")
    expected_backend = config.backend.to_dict() if config.backend else None
    if recorded_backend != expected_backend:
        raise PredictError("cannot resume: backend configuration differs from existing run")
    if config.backend is not None:
        recorded_artifact = (recorded_backend or {}).get("artifact")
        expected_artifact = config.backend.artifact.to_dict()
        if recorded_artifact != expected_artifact:
            raise PredictError("cannot resume: artifact identity differs from existing run")
        recorded_timing = existing_meta.get("timing_method")
        if recorded_timing != TIMING_METHOD_E2E:
            raise PredictError(
                "cannot resume: timing method differs from the existing research run"
            )
    else:
        recorded_timing = existing_meta.get("timing_method")
        if recorded_timing not in (None, TIMING_METHOD_LEGACY):
            raise PredictError(
                "cannot resume: legacy run has a non-legacy timing method"
            )


def _read_meta(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PredictError(f"cannot resume: {path} is missing")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PredictError(f"cannot resume: invalid {path}: {exc}") from exc
