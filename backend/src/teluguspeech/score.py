"""Join written hypotheses with references and compute WER/CER.

Scoring is a separate step by design: the predictor never sees references,
and this module refuses predictions that contain reference fields.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from teluguspeech.config import NormalizationConfig
from teluguspeech.io_utils import read_jsonl, utc_now_iso, write_json
from teluguspeech.manifest import load_references
from teluguspeech.metrics import aggregate_scores, score_pair

SCHEMA_VERSION = 1


class ScoreError(ValueError):
    """Raised when predictions and references cannot be scored safely."""


def run_score(
    predictions_path: str | Path,
    references_path: str | Path,
    out_path: str | Path,
    normalization: NormalizationConfig,
    *,
    run_meta_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    predictions_path = Path(predictions_path)
    references_path = Path(references_path)
    out_path = Path(out_path)
    protected_paths = [
        ("predictions", predictions_path),
        ("references", references_path),
    ]
    if run_meta_path is not None:
        protected_paths.append(("run metadata", Path(run_meta_path)))
    if config_path is not None:
        protected_paths.append(("configuration", Path(config_path)))

    for label, protected_path in protected_paths:
        if _paths_alias(out_path, protected_path):
            raise ScoreError(
                f"output path {out_path} aliases protected input {label}: {protected_path}"
            )

    predictions = read_jsonl(predictions_path)
    if not predictions:
        raise ScoreError(f"no predictions in {predictions_path}")
    references = load_references(references_path)

    by_id: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(predictions):
        where = f"predictions row {index + 1}"
        utt_id = record.get("utt_id")
        if not isinstance(utt_id, str) or not utt_id:
            raise ScoreError(f"{where}: 'utt_id' must be a non-empty string")
        hypothesis = record.get("hypothesis")
        if not isinstance(hypothesis, str):
            raise ScoreError(f"{where}: 'hypothesis' must be a string")
        leaked = [key for key in record if key.startswith("reference")]
        if leaked:
            raise ScoreError(
                f"{where}: predictions contain reference field(s) {leaked}; "
                "this indicates supervision leaked into the inference artifact"
            )
        if utt_id in by_id:
            raise ScoreError(f"{where}: duplicate utt_id {utt_id!r}")
        by_id[utt_id] = record

    missing_predictions = sorted(set(references) - set(by_id))
    missing_references = sorted(set(by_id) - set(references))
    if missing_predictions:
        raise ScoreError(
            f"{len(missing_predictions)} reference(s) have no prediction: "
            f"{', '.join(missing_predictions[:5])}"
        )
    if missing_references:
        raise ScoreError(
            f"{len(missing_references)} prediction(s) have no reference: "
            f"{', '.join(missing_references[:5])}"
        )

    per_utterance: list[dict[str, Any]] = []
    for utt_id, record in by_id.items():
        per_utterance.append(
            score_pair(
                references[utt_id],
                record["hypothesis"],
                normalization,
                utt_id=utt_id,
            )
        )

    corpus = aggregate_scores(per_utterance)

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now_iso(),
        "predictions_file": str(predictions_path),
        "references_file": str(references_path),
        "normalization": normalization.__dict__.copy(),
        "corpus": corpus,
        "per_utterance": per_utterance,
    }

    model_info = _consistent_model_info(predictions)
    if model_info:
        result["model"] = model_info

    if run_meta_path is not None:
        meta_path = Path(run_meta_path)
        if meta_path.is_file():
            import json

            result["run_meta"] = json.loads(meta_path.read_text(encoding="utf-8"))

    write_json(out_path, result)
    return result


def _paths_alias(output_path: Path, input_path: Path) -> bool:
    try:
        if output_path.resolve(strict=False) == input_path.resolve(strict=False):
            return True
    except (OSError, RuntimeError) as exc:
        raise ScoreError(f"could not safely resolve output/input paths: {exc}") from exc

    try:
        return output_path.samefile(input_path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise ScoreError(f"could not safely compare output/input paths: {exc}") from exc


def _consistent_model_info(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    pairs = {
        (record.get("model_id"), record.get("model_revision"))
        for record in predictions
    }
    if len(pairs) != 1:
        return {}
    model_id, revision = next(iter(pairs))
    if not model_id or not revision:
        return {}
    return {"model_id": model_id, "model_revision": revision}
