"""Command line entry point: validate, predict, correct, score, and compare."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from teluguspeech import __version__
from teluguspeech.compare import CompareError, run_compare
from teluguspeech.config import ConfigError, RunConfig
from teluguspeech.correction import CorrectionError, run_correct
from teluguspeech.dataset import (
    CATEGORIES,
    DatasetError,
    freeze_dataset,
    prepare_dataset,
    validate_prepared_dataset,
)
from teluguspeech.io_utils import SerializationError
from teluguspeech.manifest import (
    ManifestError,
    load_manifest,
    load_references,
    manifest_summary,
    missing_audio,
)
from teluguspeech.metrics import MetricError
from teluguspeech.predict import PredictError, TruncationError, run_predict
from teluguspeech.score import ScoreError, run_score


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="teluguspeech",
        description=(
            "Evaluation foundation for Telugu ASR with conservative, "
            "formatting-only correction (no UI or training)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"teluguspeech {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser(
        "validate", help="validate a manifest (and optionally its references)"
    )
    validate.add_argument("--manifest", required=True, help="manifest JSONL path")
    validate.add_argument("--references", help="optional references JSONL path")
    validate.add_argument(
        "--data-root",
        help="root that relative audio_path values resolve against; checks file existence",
    )
    validate.set_defaults(func=_cmd_validate)

    predict = subparsers.add_parser("predict", help="run baseline inference from a manifest")
    predict.add_argument("--config", required=True, help="run configuration JSON")
    predict.add_argument("--manifest", required=True, help="manifest JSONL path")
    predict.add_argument("--data-root", required=True, help="root for relative audio_path values")
    predict.add_argument("--out", required=True, help="output directory for the run")
    predict.add_argument("--limit", type=int, help="only process the first N manifest rows")
    predict.add_argument("--resume", action="store_true", help="continue an interrupted run")
    predict.add_argument(
        "--allow-download",
        action="store_true",
        help="allow Hugging Face downloads if the pinned model is not cached",
    )
    predict.set_defaults(func=_cmd_predict)

    score = subparsers.add_parser("score", help="score predictions against references")
    score.add_argument("--config", required=True, help="run configuration JSON (normalization)")
    score.add_argument("--predictions", required=True, help="predictions JSONL path")
    score.add_argument("--references", required=True, help="references JSONL path")
    score.add_argument("--out", required=True, help="metrics JSON output path")
    score.add_argument(
        "--run-meta",
        help="optional run_meta.json to embed in the metrics output",
    )
    score.set_defaults(func=_cmd_score)

    correct = subparsers.add_parser(
        "correct",
        help="apply conservative formatting-only correction to raw predictions",
    )
    correct.add_argument("--predictions", required=True, help="raw predictions JSONL path")
    correct.add_argument("--manifest", required=True, help="manifest used for the run")
    correct.add_argument("--run-meta", required=True, help="run_meta.json from the raw run")
    correct.add_argument("--out", required=True, help="new corrected predictions JSONL path")
    correct.add_argument(
        "--meta",
        help="correction metadata JSON path (default: <out>.meta.json)",
    )
    correct.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing an existing corrected artifact (never the raw source)",
    )
    correct.set_defaults(func=_cmd_correct)

    dataset_prepare = subparsers.add_parser(
        "dataset-prepare",
        help="prepare manifest, references and integrity files from private metadata",
    )
    dataset_prepare.add_argument("--metadata", required=True, help="private source metadata JSONL")
    dataset_prepare.add_argument("--audio-root", required=True, help="root for relative audio_path values")
    dataset_prepare.add_argument("--dataset", required=True, help="dataset identifier for manifests")
    dataset_prepare.add_argument("--dataset-config", required=True, help="dataset configuration label")
    dataset_prepare.add_argument("--license", required=True, help="explicit license identifier")
    dataset_prepare.add_argument("--manifest-out", required=True, help="transcript-free manifest output")
    dataset_prepare.add_argument("--references-out", required=True, help="private references output")
    dataset_prepare.add_argument("--integrity-out", required=True, help="SHA-256 integrity record output")
    dataset_prepare.add_argument(
        "--run-config",
        help="optional run configuration JSON supplying normalization settings",
    )
    dataset_prepare.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing non-frozen outputs (never a frozen integrity record)",
    )
    dataset_prepare.add_argument("--min-utterances", type=int, default=1)
    dataset_prepare.add_argument("--min-speakers", type=int, default=1)
    dataset_prepare.add_argument(
        "--require-categories",
        default=",".join(CATEGORIES),
        help="comma-separated categories that must be present (default: all)",
    )
    dataset_prepare.set_defaults(func=_cmd_dataset_prepare)

    dataset_validate = subparsers.add_parser(
        "dataset-validate",
        help="revalidate a prepared dataset and verify stored SHA-256 values",
    )
    dataset_validate.add_argument("--integrity", required=True, help="integrity JSON path")
    dataset_validate.add_argument("--audio-root", required=True, help="root for relative audio_path values")
    dataset_validate.add_argument("--metadata", help="optional source metadata to hash-check")
    dataset_validate.add_argument("--min-utterances", type=int, default=1)
    dataset_validate.add_argument("--min-speakers", type=int, default=1)
    dataset_validate.add_argument(
        "--require-categories",
        default=",".join(CATEGORIES),
        help="comma-separated categories that must be present (default: all)",
    )
    dataset_validate.set_defaults(func=_cmd_dataset_validate)

    dataset_freeze = subparsers.add_parser(
        "dataset-freeze",
        help="validate and freeze a dataset with explicit owner attestations",
    )
    dataset_freeze.add_argument("--integrity", required=True, help="integrity JSON path")
    dataset_freeze.add_argument("--audio-root", required=True, help="root for relative audio_path values")
    dataset_freeze.add_argument("--metadata", help="optional source metadata to hash-check")
    dataset_freeze.add_argument("--min-utterances", type=int, default=1)
    dataset_freeze.add_argument("--min-speakers", type=int, default=1)
    dataset_freeze.add_argument(
        "--require-categories",
        default=",".join(CATEGORIES),
        help="comma-separated categories that must be present (default: all)",
    )
    dataset_freeze.add_argument(
        "--consent-verified",
        action="store_true",
        help="owner attests that consent records were verified",
    )
    dataset_freeze.add_argument(
        "--provenance-verified",
        action="store_true",
        help="owner attests that recording provenance was verified",
    )
    dataset_freeze.add_argument(
        "--approve-for-evaluation",
        action="store_true",
        help="owner explicitly approves the frozen dataset for evaluation",
    )
    dataset_freeze.set_defaults(func=_cmd_dataset_freeze)

    compare = subparsers.add_parser(
        "compare",
        help="compare raw and corrected hypotheses on the same references",
    )
    compare.add_argument(
        "--predictions",
        required=True,
        help="corrected predictions JSONL containing both hypotheses",
    )
    compare.add_argument("--references", required=True, help="references JSONL path")
    compare.add_argument("--config", required=True, help="run configuration JSON (normalization)")
    compare.add_argument("--out", required=True, help="comparison metrics JSON output path")
    compare.set_defaults(func=_cmd_compare)

    return parser


def _cmd_validate(args: argparse.Namespace) -> int:
    records = load_manifest(args.manifest)
    summary = manifest_summary(records)
    result: dict[str, Any] = {"ok": True, "manifest": summary}

    if args.data_root:
        missing = missing_audio(records, args.data_root)
        result["missing_audio"] = len(missing)
        if missing:
            result["ok"] = False
            result["missing_audio_ids"] = missing[:20]

    if args.references:
        references = load_references(args.references)
        manifest_ids = {record.utt_id for record in records}
        reference_ids = set(references)
        result["references"] = {
            "count": len(references),
            "missing_for_predictions": sorted(manifest_ids - reference_ids)[:20],
            "without_predictions": sorted(reference_ids - manifest_ids)[:20],
        }
        if manifest_ids != reference_ids:
            result["ok"] = False

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


def _cmd_predict(args: argparse.Namespace) -> int:
    config = RunConfig.from_json_file(args.config)
    summary = run_predict(
        config,
        args.manifest,
        args.data_root,
        args.out,
        limit=args.limit,
        resume=args.resume,
        allow_download=args.allow_download,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    config = RunConfig.from_json_file(args.config)
    result = run_score(
        args.predictions,
        args.references,
        args.out,
        config.normalization,
        run_meta_path=args.run_meta,
        config_path=args.config,
    )
    corpus = result["corpus"]
    print(
        f"utterances={corpus['utterances']} "
        f"WER={100 * corpus['wer']:.2f}% "
        f"CER={100 * corpus['cer']:.2f}% "
        f"(WER {corpus['wer_counts']['errors']}/{corpus['wer_counts']['ref_len']} words, "
        f"CER {corpus['cer_counts']['errors']}/{corpus['cer_counts']['ref_len']} chars)"
    )
    print(f"wrote {Path(args.out)}")
    return 0


def _cmd_correct(args: argparse.Namespace) -> int:
    result = run_correct(
        args.predictions,
        args.manifest,
        args.run_meta,
        args.out,
        meta_out=args.meta,
        overwrite=args.overwrite,
    )
    frequencies = ", ".join(
        f"{rule}={count}" for rule, count in result["edits_by_rule"].items()
    )
    print(
        f"utterances={result['utterances']} "
        f"changed={result['changed_utterances']} "
        f"rules=[{frequencies}]"
    )
    print(f"correction_version={result['correction_version']}")
    print(f"wrote {Path(args.out)}")
    print(f"wrote {result['meta_file']}")
    return 0


def _parse_categories(value: str) -> tuple[str, ...]:
    categories = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = set(categories) - set(CATEGORIES)
    if unknown:
        raise DatasetError(f"unknown categories: {sorted(unknown)}")
    return categories


def _cmd_dataset_prepare(args: argparse.Namespace) -> int:
    normalization = None
    if args.run_config:
        normalization = RunConfig.from_json_file(args.run_config).normalization
    prepared = prepare_dataset(
        args.metadata,
        args.audio_root,
        manifest_path=args.manifest_out,
        references_path=args.references_out,
        integrity_path=args.integrity_out,
        dataset=args.dataset,
        config=args.dataset_config,
        license_id=args.license,
        normalization=normalization,
        overwrite=args.overwrite,
        min_utterances=args.min_utterances,
        min_speakers=args.min_speakers,
        require_categories=_parse_categories(args.require_categories),
    )
    result = {
        "manifest": str(prepared.manifest_path),
        "references": str(prepared.references_path),
        "integrity": str(prepared.integrity_path),
        "statistics": prepared.integrity["statistics"],
        "structurally_valid": True,
        "frozen": False,
        "consent_and_provenance_verified": False,
        "approved_for_evaluation": False,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_dataset_validate(args: argparse.Namespace) -> int:
    report = validate_prepared_dataset(
        args.integrity,
        args.audio_root,
        metadata_path=args.metadata,
        min_utterances=args.min_utterances,
        min_speakers=args.min_speakers,
        require_categories=_parse_categories(args.require_categories),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


def _cmd_dataset_freeze(args: argparse.Namespace) -> int:
    report = freeze_dataset(
        args.integrity,
        args.audio_root,
        consent_verified=args.consent_verified,
        provenance_verified=args.provenance_verified,
        approve_for_evaluation=args.approve_for_evaluation,
        metadata_path=args.metadata,
        min_utterances=args.min_utterances,
        min_speakers=args.min_speakers,
        require_categories=_parse_categories(args.require_categories),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    config = RunConfig.from_json_file(args.config)
    result = run_compare(
        args.predictions,
        args.references,
        args.out,
        config.normalization,
    )
    corpus = result["corpus"]
    counts = result["counts"]
    print(
        f"utterances={corpus['utterances']} "
        f"baseline WER={100 * corpus['baseline']['wer']:.2f}% "
        f"CER={100 * corpus['baseline']['cer']:.2f}% "
        f"corrected WER={100 * corpus['corrected']['wer']:.2f}% "
        f"CER={100 * corpus['corrected']['cer']:.2f}% "
        f"delta WER={corpus['delta_wer_pp']:+.2f}pp "
        f"delta CER={corpus['delta_cer_pp']:+.2f}pp"
    )
    print(
        f"improved={counts['improved']} regressed={counts['regressed']} "
        f"unchanged={counts['unchanged']} mixed={counts['mixed']} "
        f"(negative delta is better)"
    )
    print(f"wrote {Path(args.out)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except TruncationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (
        CompareError,
        ConfigError,
        CorrectionError,
        DatasetError,
        ManifestError,
        SerializationError,
        MetricError,
        ScoreError,
        PredictError,
        FileNotFoundError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
