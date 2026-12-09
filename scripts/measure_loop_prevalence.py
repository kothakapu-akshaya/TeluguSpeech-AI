#!/usr/bin/env python3
"""Measure repeated-span (decoding-loop) prevalence in written predictions (C2).

This is a text-only measurement. It reads a predictions JSONL file that the
caller explicitly authorizes, applies the C2 detector to each raw hypothesis and
writes aggregate counts plus a text-free audit to an external path. It does not
load a model, read audio or open references.

Usage:
    PYTHONPATH=backend/src python scripts/measure_loop_prevalence.py \
        --predictions /path/to/predictions.jsonl \
        --out /path/to/loop_prevalence.json
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from teluguspeech.correction_repetition import (
    DEFAULT_REPETITION_CONFIG,
    RepetitionConfig,
    collapse_repetitions,
)
from teluguspeech.io_utils import read_jsonl, utc_now_iso, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, help="authorized raw predictions JSONL")
    parser.add_argument("--out", required=True, help="external aggregate/audit JSON path")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output")
    parser.add_argument("--max-ngram", type=int, default=DEFAULT_REPETITION_CONFIG.max_ngram)
    parser.add_argument(
        "--max-removed-fraction",
        type=float,
        default=DEFAULT_REPETITION_CONFIG.max_removed_fraction,
    )
    args = parser.parse_args()

    out_path = Path(args.out).expanduser()
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite existing output: {out_path}")

    config = RepetitionConfig(
        max_ngram=args.max_ngram,
        max_removed_fraction=args.max_removed_fraction,
    )
    rows = read_jsonl(Path(args.predictions).expanduser())
    if not rows:
        raise SystemExit("no prediction rows")

    per_utterance = []
    ngram_counts: Counter[int] = Counter()
    qualifying = 0
    removals = 0
    removed_tokens = 0
    for index, row in enumerate(rows, start=1):
        utt_id = row.get("utt_id")
        hypothesis = row.get("hypothesis")
        if not isinstance(utt_id, str) or not utt_id:
            raise SystemExit(f"row {index}: missing utt_id")
        if not isinstance(hypothesis, str):
            raise SystemExit(f"row {index}: hypothesis must be a string")
        result = collapse_repetitions(hypothesis, config)
        if result.changed:
            qualifying += 1
        removals += len(result.removals)
        removed_tokens += result.removed_tokens
        for removal in result.removals:
            ngram_counts[int(removal["ngram"])] += 1
        per_utterance.append(
            {
                "utt_id": utt_id,
                "changed": result.changed,
                "removals": len(result.removals),
                "removed_tokens": result.removed_tokens,
                "ngrams": sorted({int(item["ngram"]) for item in result.removals}),
            }
        )

    summary = {
        "schema_version": 1,
        "created_at": utc_now_iso(),
        "predictions_file": Path(args.predictions).name,
        "config": {
            "max_ngram": config.max_ngram,
            "max_removed_fraction": config.max_removed_fraction,
            "fingerprint": config.fingerprint(),
        },
        "utterances": len(per_utterance),
        "qualifying_utterances": qualifying,
        "removals": removals,
        "removed_tokens": removed_tokens,
        "removals_by_ngram": {str(key): value for key, value in sorted(ngram_counts.items())},
        "per_utterance": per_utterance,
    }
    write_json(out_path, summary)

    print(f"utterances={len(per_utterance)}")
    print(f"qualifying_utterances={qualifying}")
    print(f"removals={removals}")
    print(f"removed_tokens={removed_tokens}")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
