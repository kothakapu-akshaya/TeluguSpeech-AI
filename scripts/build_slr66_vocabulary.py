#!/usr/bin/env python3
"""Build a private Telugu frequency vocabulary from authorized SLR66 train text.

Reads only a references JSONL file that the caller explicitly supplies. The
output artifact keeps aggregate metadata and the frequency table, never the
source transcripts. SLR66 is CC BY-SA 4.0; the derived vocabulary is private,
research-only and must not be published without a separate licensing decision.

Usage:
    PYTHONPATH=backend/src python scripts/build_slr66_vocabulary.py \
        --references /path/to/slr66_train.references.jsonl \
        --out /path/to/private/slr66_train_vocab.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from teluguspeech.correction_lexical import build_frequency_vocabulary
from teluguspeech.io_utils import read_jsonl, sha256_file, utc_now_iso, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", required=True, help="authorized training references JSONL")
    parser.add_argument("--out", required=True, help="private vocabulary artifact JSON path")
    parser.add_argument(
        "--split-label",
        default="SLR66 train",
        help="metadata label for the source split (default: SLR66 train)",
    )
    parser.add_argument(
        "--source-label",
        default="OpenSLR SLR66 train split (sentence-disjoint split v1)",
        help="metadata source label recorded in the artifact",
    )
    parser.add_argument(
        "--license-label",
        default="CC-BY-SA-4.0",
        help="metadata license label recorded in the artifact",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace an existing artifact")
    args = parser.parse_args()

    references_path = Path(args.references).expanduser()
    out_path = Path(args.out).expanduser()
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite existing artifact: {out_path}")

    rows = read_jsonl(references_path)
    if not rows:
        raise SystemExit(f"no reference rows in {references_path}")
    texts = []
    seen: set[str] = set()
    for index, row in enumerate(rows, start=1):
        utt_id = row.get("utt_id")
        text = row.get("reference")
        if not isinstance(utt_id, str) or not utt_id:
            raise SystemExit(f"row {index}: missing utt_id")
        if utt_id in seen:
            raise SystemExit(f"row {index}: duplicate utt_id {utt_id!r}")
        if not isinstance(text, str):
            raise SystemExit(f"row {index}: 'reference' must be a string")
        seen.add(utt_id)
        texts.append(text)

    vocabulary, stats = build_frequency_vocabulary(
        texts,
        source=args.source_label,
        license=args.license_label,
    )
    source_sha = sha256_file(references_path)
    payload = vocabulary.to_payload(
        {
            "created_at": utc_now_iso(),
            "split_label": args.split_label,
            "references_sha256": source_sha,
            "references_file": references_path.name,
        }
    )
    write_json(out_path, payload)

    print(f"utterances={stats['utterances']}")
    print(f"raw_tokens={stats['raw_tokens']}")
    print(f"telugu_tokens={stats['telugu_tokens']}")
    print(f"types={stats['types']}")
    print(f"singleton_types={stats['singleton_types']}")
    print(f"latin_tokens={stats['latin_tokens']}")
    print(f"references_sha256={source_sha}")
    print(f"vocabulary_fingerprint={vocabulary.fingerprint()}")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
