#!/usr/bin/env python3
"""Build a private native-to-Latin restoration index (Phase 5, text only).

The index is built from the authorized Aksharantar Telugu JSONL and a licensed
English wordlist. Source labels, split labels and license labels are caller
attestations supplied on the command line and are recorded verbatim. The script
also records source SHA-256 values and aggregate counts; no development
predictions or references are read. The output is a private research artifact
and must stay outside Git.

Usage:
    PYTHONPATH=backend/src python scripts/build_bilingual_index.py \
        --aksharantar /path/to/tel_train.json \
        --english-wordlist /usr/share/dict/american-english \
        --out /path/to/private/bilingual_index.json \
        --source-label "Aksharantar Telugu" \
        --split-label "train" \
        --aksharantar-license-label "CC-BY-4.0 manual / CC0-1.0 mined" \
        --english-license-label "SCOWL/wamerican permissive (verified package copyright)"
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from teluguspeech.correction_bilingual import (
    MAX_CANDIDATE_DEPTH,
    build_bilingual_index,
)
from teluguspeech.io_utils import sha256_file, utc_now_iso, write_json


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise SystemExit(
                    f"{path}:{line_number}: expected a JSON object, "
                    f"got {type(value).__name__}"
                )
            yield value


def _iter_wordlist(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            word = line.strip()
            if word:
                yield word


def _reject_repo_output(path: Path, label: str) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    resolved = path.resolve()
    if resolved == repo_root or resolved.is_relative_to(repo_root):
        raise SystemExit(
            f"refusing to write {label} inside the repository; choose an external private path"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aksharantar", required=True, help="Aksharantar Telugu JSONL")
    parser.add_argument(
        "--english-wordlist", required=True, help="licensed English wordlist"
    )
    parser.add_argument(
        "--out", required=True, help="private restoration index JSON path"
    )
    parser.add_argument(
        "--source-label",
        required=True,
        help="caller attestation of the Aksharantar source",
    )
    parser.add_argument(
        "--split-label",
        required=True,
        help="caller attestation of the split used to build the index",
    )
    parser.add_argument(
        "--aksharantar-license-label",
        required=True,
        help="caller attestation of the Aksharantar license terms",
    )
    parser.add_argument(
        "--english-license-label",
        required=True,
        help="caller attestation of the English wordlist license terms",
    )
    parser.add_argument(
        "--candidate-depth",
        type=int,
        default=MAX_CANDIDATE_DEPTH,
        help=f"maximum candidates retained per native token (1-{MAX_CANDIDATE_DEPTH}, default: 5)",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing index"
    )
    args = parser.parse_args()

    aksharantar_path = Path(args.aksharantar).expanduser()
    wordlist_path = Path(args.english_wordlist).expanduser()
    out_path = Path(args.out).expanduser()
    if args.candidate_depth < 1 or args.candidate_depth > MAX_CANDIDATE_DEPTH:
        raise SystemExit(
            f"--candidate-depth must be between 1 and {MAX_CANDIDATE_DEPTH}"
        )
    _reject_repo_output(out_path, "index artifact")
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite existing index: {out_path}")

    aksharantar_sha = sha256_file(aksharantar_path)
    wordlist_sha = sha256_file(wordlist_path)
    index, stats = build_bilingual_index(
        _iter_jsonl(aksharantar_path),
        _iter_wordlist(wordlist_path),
        candidate_depth=args.candidate_depth,
        source_label=args.source_label,
        split_label=args.split_label,
        aksharantar_license_label=args.aksharantar_license_label,
        english_license_label=args.english_license_label,
        extra_metadata={
            "created_at": utc_now_iso(),
            "aksharantar_file": aksharantar_path.name,
            "aksharantar_sha256": aksharantar_sha,
            "english_wordlist_file": wordlist_path.name,
            "english_wordlist_sha256": wordlist_sha,
        },
    )
    if index.size == 0:
        raise SystemExit(
            "no eligible native/candidate pairs; refusing to write an empty index"
        )

    payload = index.to_payload()
    write_json(out_path, payload)

    print(f"rows_read={stats['rows_read']}")
    print(f"valid_pairs={stats['valid_pairs']}")
    print(f"native_types={index.size}")
    print(f"candidate_pairs_kept={index.candidate_pairs}")
    print(
        f"candidate_pairs_dropped_by_depth={stats['candidate_pairs_dropped_by_depth']}"
    )
    print(f"aksharantar_sha256={aksharantar_sha}")
    print(f"english_wordlist_sha256={wordlist_sha}")
    print(f"index_fingerprint={index.fingerprint()}")
    print(f"provenance_fingerprint={index.provenance_fingerprint()}")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
