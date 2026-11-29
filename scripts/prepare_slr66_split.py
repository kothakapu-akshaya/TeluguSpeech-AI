#!/usr/bin/env python3
"""Prepare a frozen, sentence-disjoint SLR66 evaluation split (E1B).

Reads the external SLR66 master manifest, verifies source hashes, computes a
documented surface-normalized sentence grouping key, assigns each distinct
sentence to train/dev/test by a deterministic SHA-256 hash, and writes:

  * a frozen split definition (external, outside Git)
  * its SHA-256
  * project-schema metadata manifests (in-repo, transcript-free)
  * raw reference JSONL files (external, verbatim transcripts)

Audio and raw references stay outside Git. Metadata manifests contain no
transcripts. No inference, scoring, training, or model changes occur.

Usage:
    PYTHONPATH=backend/src python scripts/prepare_slr66_split.py \\
        --data-root ~/TeluguSpeech-Datasets/SLR66/extracted \\
        --source-manifest ~/TeluguSpeech-Datasets/SLR66/slr66_master_manifest.jsonl \\
        --source-dir ~/TeluguSpeech-Datasets/SLR66 \\
        --out-split ~/TeluguSpeech-Datasets/SLR66/slr66_split_v1.json \\
        --out-manifest-prefix data/manifests/slr66_te \\
        --out-refs-dir ~/TeluguSpeech-Datasets/SLR66/refs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ZERO_WIDTH = frozenset("\u200b\u200c\u200d\u2060\ufeff")

ARCHIVE_SHA256 = {
    "te_in_female.zip": "3aa3c22d6fad33ed68951f4934ae47349ee76b77220d8261ec3bda8c24bf42b2",
    "te_in_male.zip": "f8a0f239d39088b6702a2186681e2874328e9fcd9bfa6a0dd9e1dc5695be3185",
}
MASTER_MANIFEST_SHA256 = "5513f31e2137cbdcf66bc0f4a8bc433c4fa4440109ddfc4285d95bfde0cb8174"

EXPECTED_UTTERANCES = 4448
EXPECTED_RAW_DISTINCT = 3112
EXPECTED_GROUPS = 2731
EXPECTED_SPLIT_GROUPS = {"train": 2179, "dev": 285, "test": 267}
EXPECTED_SPLIT_UTTS = {"train": 3531, "dev": 470, "test": 447}
GENDER_MAP = {"female": "FEMALE", "male": "MALE"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def group_key(raw: str) -> str:
    """Surface-normalized sentence grouping key (E1B spec, v1).

    Steps (in order): NFC -> zero-width removal -> trailing literal backslash-n
    strip -> punctuation removal -> ASCII lower-case -> whitespace collapse.
    Raw references are NEVER modified; this key is for split assignment only.
    """
    if not isinstance(raw, str):
        raise TypeError(f"transcript must be str, got {type(raw).__name__}")
    t = unicodedata.normalize("NFC", raw)
    t = "".join(ch for ch in t if ch not in ZERO_WIDTH)
    if t.endswith("\\n"):
        t = t[:-2]
    t = "".join(ch for ch in t if not unicodedata.category(ch).startswith("P"))
    t = "".join(ch.lower() if ch.isascii() else ch for ch in t)
    t = " ".join(t.split())
    return t


def assign_split(g: str) -> str:
    """Deterministic 80/10/10 split by distinct sentence (SHA-256, first 8 hex)."""
    r = int(hashlib.sha256(g.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if r < 0.8:
        return "train"
    if r < 0.9:
        return "dev"
    return "test"


def atomic_write(path: Path, content: str, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise SystemExit(f"refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare frozen SLR66 sentence-disjoint split (E1B).")
    parser.add_argument("--data-root", required=True, help="root for relative audio_path values")
    parser.add_argument("--source-manifest", required=True, help="slr66_master_manifest.jsonl path")
    parser.add_argument("--source-dir", required=True, help="directory containing source archives")
    parser.add_argument("--out-split", required=True, help="frozen split definition JSON path (external)")
    parser.add_argument("--out-manifest-prefix", required=True, help="prefix for in-repo manifests, e.g. data/manifests/slr66_te")
    parser.add_argument("--out-refs-dir", required=True, help="directory for external raw reference JSONL files")
    parser.add_argument("--overwrite", action="store_true", help="allow overwriting existing outputs")
    args = parser.parse_args()

    source_manifest = Path(args.source_manifest).expanduser().resolve()
    source_dir = Path(args.source_dir).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    out_split = Path(args.out_split).expanduser().resolve()
    manifest_prefix = Path(args.out_manifest_prefix)
    if not manifest_prefix.is_absolute():
        manifest_prefix = (Path.cwd() / manifest_prefix).resolve()
    refs_dir = Path(args.out_refs_dir).expanduser().resolve()

    # --- verify source hashes ---
    print("[1/8] verifying source hashes ...")
    sm_sha = sha256_file(source_manifest)
    if sm_sha != MASTER_MANIFEST_SHA256:
        raise SystemExit(f"source manifest hash mismatch: got {sm_sha}, expected {MASTER_MANIFEST_SHA256}")
    for name, expected in ARCHIVE_SHA256.items():
        p = source_dir / name
        if not p.is_file():
            raise SystemExit(f"missing source archive: {p}")
        got = sha256_file(p)
        if got != expected:
            raise SystemExit(f"archive hash mismatch for {name}: got {got}, expected {expected}")
    print("  source manifest + both archives: OK")

    # --- load master manifest ---
    print("[2/8] loading master manifest ...")
    rows: list[dict[str, Any]] = []
    with source_manifest.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if len(rows) != EXPECTED_UTTERANCES:
        raise SystemExit(f"expected {EXPECTED_UTTERANCES} rows, got {len(rows)}")
    utt_ids = [r["utt_id"] for r in rows]
    audio_paths = [r["audio_path"] for r in rows]
    if len(set(utt_ids)) != len(utt_ids):
        raise SystemExit("duplicate utt_id in source manifest")
    if len(set(audio_paths)) != len(audio_paths):
        raise SystemExit("duplicate audio_path in source manifest")

    # --- audio resolution check ---
    print("[3/8] checking audio resolution ...")
    missing_audio = []
    for r in rows:
        p = data_root / r["audio_path"]
        if not p.is_file():
            missing_audio.append(r["utt_id"])
    if missing_audio:
        raise SystemExit(f"missing audio for {len(missing_audio)} utterances: {missing_audio[:10]}")
    print(f"  all {len(rows)} audio files resolve: OK")

    # --- compute grouping keys ---
    print("[4/8] computing grouping keys ...")
    raw_to_key = {r["utt_id"]: group_key(r["transcript"]) for r in rows}
    distinct_raw = set(r["transcript"] for r in rows)
    distinct_keys = sorted(set(raw_to_key.values()))
    if len(distinct_raw) != EXPECTED_RAW_DISTINCT:
        raise SystemExit(f"distinct raw count {len(distinct_raw)} != {EXPECTED_RAW_DISTINCT}")
    if len(distinct_keys) != EXPECTED_GROUPS:
        raise SystemExit(f"distinct group count {len(distinct_keys)} != {EXPECTED_GROUPS}")

    # --- assign splits ---
    key_to_split = {g: assign_split(g) for g in distinct_keys}
    # verify exact counts
    group_counts = Counter(key_to_split.values())
    utt_counts = Counter(key_to_split[raw_to_key[r["utt_id"]]] for r in rows)
    if dict(group_counts) != EXPECTED_SPLIT_GROUPS:
        raise SystemExit(f"group counts {dict(group_counts)} != {EXPECTED_SPLIT_GROUPS}")
    if dict(utt_counts) != EXPECTED_SPLIT_UTTS:
        raise SystemExit(f"utterance counts {dict(utt_counts)} != {EXPECTED_SPLIT_UTTS}")

    # --- sentence-disjointness check ---
    print("[5/8] checking sentence-disjointness ...")
    split_keys = defaultdict(set)
    for g, s in key_to_split.items():
        split_keys[s].add(g)
    for a in ("train", "dev", "test"):
        for b in ("train", "dev", "test"):
            if a < b and (split_keys[a] & split_keys[b]):
                raise SystemExit(f"sentence leakage between {a} and {b}: {len(split_keys[a] & split_keys[b])} shared groups")
    print("  0 shared grouping keys across splits: OK")

    # --- gender parity sanity (no hard threshold, just report) ---

    # --- build frozen split definition ---
    print("[6/8] writing frozen split definition ...")
    splits_obj = {s: sorted(r["utt_id"] for r in rows if key_to_split[raw_to_key[r["utt_id"]]] == s) for s in ("train", "dev", "test")}
    split_def = {
        "version": "slr66-split-v1",
        "strategy": "sentence-disjoint-by-surface-normalized-grouping-key",
        "source_manifest_sha256": MASTER_MANIFEST_SHA256,
        "female_archive_sha256": ARCHIVE_SHA256["te_in_female.zip"],
        "male_archive_sha256": ARCHIVE_SHA256["te_in_male.zip"],
        "grouping_key_spec": "v1: NFC; remove zero-width; strip trailing literal backslash-n; remove punctuation (Unicode P*); lowercase ASCII; collapse whitespace",
        "thresholds": {"train": "<0.8", "dev": "0.8<=r<0.9", "test": ">=0.9", "r": "int(sha256(key_utf8).hexdigest()[:8],16)/0xFFFFFFFF"},
        "counts": {
            "groups": {s: group_counts[s] for s in ("train", "dev", "test")},
            "utterances": {s: utt_counts[s] for s in ("train", "dev", "test")},
            "distinct_raw_transcripts": len(distinct_raw),
            "distinct_grouping_keys": len(distinct_keys),
        },
        "splits": splits_obj,
    }
    split_json = json.dumps(split_def, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    atomic_write(out_split, split_json, args.overwrite)
    split_sha = hashlib.sha256(split_json.encode("utf-8")).hexdigest()
    atomic_write(out_split.with_suffix(".sha256"), split_sha + "\n", args.overwrite)

    # --- build manifests + external references ---
    print("[7/8] writing manifests and external references ...")
    archive_sha = {
        "te_in_female.zip": ARCHIVE_SHA256["te_in_female.zip"],
        "te_in_male.zip": ARCHIVE_SHA256["te_in_male.zip"],
    }
    refs_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test"):
        split_rows = [r for r in rows if key_to_split[raw_to_key[r["utt_id"]]] == split]
        # manifest (in-repo, metadata only, no transcripts)
        manifest_lines = []
        for r in split_rows:
            manifest_lines.append(json.dumps({
                "utt_id": r["utt_id"],
                "audio_path": r["audio_path"],
                "dataset": "openslr/SLR66",
                "config": "te",
                "split": split,
                "license": "CC-BY-SA-4.0",
                "duration_s": r["duration_s"],
                "speaker_id": r["speaker_id"],
                "gender": GENDER_MAP.get(r["gender"], r["gender"].upper()),
                "dataset_revision": archive_sha.get(r.get("source_archive", ""), ""),
                "notes": "SLR66 candidate_unverified speaker_id; sentence-disjoint split v1; model-associated corpus (exposure unknown); literal backslash-n artifact retained in raw reference",
            }, sort_keys=True, ensure_ascii=False))
        manifest_path = Path(f"{args.out_manifest_prefix}_slr66_{split}.jsonl")
        atomic_write(manifest_path, "\n".join(manifest_lines) + "\n", args.overwrite)

        # references (external, verbatim)
        ref_lines = []
        for r in split_rows:
            ref_lines.append(json.dumps({
                "utt_id": r["utt_id"],
                "reference": r["transcript"],
            }, sort_keys=True, ensure_ascii=False))
        ref_path = refs_dir / f"slr66_te_{split}.references.jsonl"
        atomic_write(ref_path, "\n".join(ref_lines) + "\n", args.overwrite)

    # --- final validation summary ---
    print("[8/8] final validation ...")
    # ID parity
    for split in ("train", "dev", "test"):
        m = [json.loads(line) for line in open(f"{args.out_manifest_prefix}_slr66_{split}.jsonl", encoding="utf-8")]
        r = [json.loads(line) for line in open(refs_dir / f"slr66_te_{split}.references.jsonl", encoding="utf-8")]
        assert len(m) == len(r), f"{split}: count mismatch"
        assert {x["utt_id"] for x in m} == {x["utt_id"] for x in r}, f"{split}: ID mismatch"
        assert len({x["utt_id"] for x in m}) == len(m), f"{split}: duplicate utt_id"
        # audio resolution
        for rec in m:
            if not (data_root / rec["audio_path"]).is_file():
                raise SystemExit(f"{split}: missing audio {rec['audio_path']}")
    # reproducibility: recompute split file hash
    assert sha256_file(out_split) == split_sha, "split file hash changed after write"
    print("  ID parity, audio resolution, hash reproducibility: OK")

    print()
    print("DONE")
    print(f"  split definition: {out_split}")
    print(f"  split sha256:     {split_sha}")
    print(f"  manifests:       {args.out_manifest_prefix}_slr66_{{train,dev,test}}.jsonl")
    print(f"  references:      {refs_dir}/slr66_te_{{train,dev,test}}.references.jsonl")
    print(f"  counts: train={utt_counts['train']} dev={utt_counts['dev']} test={utt_counts['test']} (groups {group_counts['train']}/{group_counts['dev']}/{group_counts['test']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
