#!/usr/bin/env python3
"""Build a 100-utterance seeded-random FLEURS Telugu expanded eval subset.

Selection: seeded random sample (seed=42) of 100 utterances from the FLEURS
te_in test split (472 available). Selection is deterministic for a fixed
archive revision and seed.

Usage:
    PYTHONPATH=src python scripts/build_fleurs_expanded.py \
      --data-root ~/.cache/teluguspeech-ai/eval \
      --out-prefix data/manifests/fleurs_te_in_test_subset100 \
      --seed 42 --limit 100
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from teluguspeech.io_utils import ensure_dir, write_jsonl  # noqa: E402

FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
TSV_URL = (
    "https://huggingface.co/datasets/google/fleurs/raw/"
    f"{FLEURS_REVISION}/data/te_in/test.tsv"
)
TAR_URL = (
    "https://huggingface.co/datasets/google/fleurs/resolve/"
    f"{FLEURS_REVISION}/data/te_in/audio/test.tar.gz"
)
EXPECTED_TAR_BYTES = 270_257_144
LICENSE = "CC-BY-4.0"
DEFAULT_SEED = 42


class BuildError(RuntimeError):
    pass


def fetch_tsv(data_root: Path) -> Path:
    path = data_root / "source" / "fleurs_te_in_test.tsv"
    if path.is_file():
        return path
    ensure_dir(path.parent)
    print(f"fetching {TSV_URL}")
    request = urllib.request.Request(TSV_URL, headers={"User-Agent": "teluguspeech-ai"})
    with urllib.request.urlopen(request, timeout=120) as response:
        path.write_bytes(response.read())
    return path


def parse_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    parsed = []
    for line_number, row in enumerate(rows, start=1):
        if len(row) < 7:
            continue
        sentence_id, filename, reference, normalized, _chars, speaker, gender = row[:7]
        if not filename.endswith(".wav") or not reference.strip():
            continue
        parsed.append({
            "sentence_id": sentence_id,
            "filename": filename,
            "reference": reference,
            "speaker_id": speaker,
            "gender": gender,
            "line_number": str(line_number),
        })
    if not parsed:
        raise BuildError(f"no usable rows in {path}")
    return parsed


def select_seeded_random(rows, limit, seed):
    # Sort by filename for deterministic ordering before sampling
    ordered = sorted(rows, key=lambda r: r["filename"])
    rng = random.Random(seed)
    selected = rng.sample(ordered, min(limit, len(ordered)))
    # Sort selected by filename for deterministic manifest order
    selected.sort(key=lambda r: r["filename"])
    return selected


def extract_selected(selected, data_root):
    wanted = {row["filename"]: row for row in selected}
    audio_dir = ensure_dir(data_root / "audio")
    found = {}
    print(f"streaming {TAR_URL}")
    request = urllib.request.Request(TAR_URL, headers={"User-Agent": "teluguspeech-ai"})
    response = urllib.request.urlopen(request, timeout=300)
    try:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                if not (member.isfile() and member.name.endswith(".wav")):
                    continue
                name = Path(member.name).name
                if name not in wanted or name in found:
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    raise BuildError(f"cannot read {member.name}")
                payload = handle.read()
                target = audio_dir / name
                if not target.is_file():
                    target.write_bytes(payload)
                import soundfile as sf
                info = sf.info(str(target))
                found[name] = {
                    "duration_s": info.frames / float(info.samplerate),
                    "sample_rate": float(info.samplerate),
                    "channels": float(info.channels),
                }
                print(f"  [{len(found)}/{len(wanted)}] {name} {found[name]['duration_s']:.2f}s")
                if len(found) == len(wanted):
                    break
    finally:
        response.close()
    missing = [name for name in wanted if name not in found]
    if missing:
        raise BuildError(f"archive did not contain: {missing[:5]}")
    return found


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=str(Path.home() / ".cache" / "teluguspeech-ai" / "eval"))
    parser.add_argument("--out-prefix", default=str(ROOT / "data" / "manifests" / "fleurs_te_in_test_subset100"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.limit <= 0:
        raise SystemExit("--limit must be positive")

    data_root = Path(args.data_root).expanduser()
    ensure_dir(data_root)
    tsv_path = fetch_tsv(data_root)
    rows = parse_rows(tsv_path)
    print(f"Parsed {len(rows)} FLEURS test rows")

    selected = select_seeded_random(rows, args.limit, args.seed)
    print(f"Selected {len(selected)} utterances (seed={args.seed})")

    # Save selection manifest (frozen) before downloading audio
    prefix = Path(args.out_prefix)
    selection_path = prefix.with_name(prefix.name + "_selection.json")
    if selection_path.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite {selection_path}")
    selection_record = {
        "dataset": "google/fleurs",
        "config": "te_in",
        "split": "test",
        "dataset_revision": FLEURS_REVISION,
        "license": LICENSE,
        "seed": args.seed,
        "selection_method": "seeded random sample (random.Random.sample) of N utterances from all test rows sorted by filename",
        "limit_requested": args.limit,
        "total_available": len(rows),
        "selected_count": len(selected),
        "selected_ids": [r["filename"] for r in selected],
        "selected_speakers": len({r["speaker_id"] for r in selected}),
        "tsv_sha256": sha256_file(tsv_path),
    }
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(json.dumps(selection_record, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote selection: {selection_path}")

    # Extract audio
    audio_meta = extract_selected(selected, data_root)

    # Create manifest + references
    manifest_records = []
    reference_records = []
    for rank, row in enumerate(selected):
        name = row["filename"]
        utt_id = f"fleurs_te_in_test_{Path(name).stem}"
        manifest_records.append({
            "utt_id": utt_id,
            "audio_path": f"audio/{name}",
            "dataset": "google/fleurs",
            "config": "te_in",
            "split": "test",
            "license": LICENSE,
            "dataset_revision": FLEURS_REVISION,
            "duration_s": round(audio_meta[name]["duration_s"], 3),
            "speaker_id": row["speaker_id"],
            "gender": "FEMALE" if row["gender"] == "female" else "MALE" if row["gender"] == "male" else row["gender"].upper(),
            "selection_rank": rank,
            "notes": f"seeded random sample (seed={args.seed}) from FLEURS te_in test; model-associated",
        })
        reference_records.append({"utt_id": utt_id, "reference": row["reference"]})

    manifest_path = prefix.with_suffix(".jsonl")
    references_path = prefix.with_name(prefix.name + ".references.jsonl")
    if not args.overwrite and (manifest_path.exists() or references_path.exists()):
        raise SystemExit(f"refusing to overwrite {manifest_path}; pass --overwrite")
    write_jsonl(manifest_path, manifest_records)
    write_jsonl(references_path, reference_records)

    summary = {
        "manifest": str(manifest_path),
        "references": str(references_path),
        "selection": str(selection_path),
        "audio_root": str(data_root / "audio"),
        "utterances": len(manifest_records),
        "total_audio_s": round(sum(m["duration_s"] for m in manifest_records), 2),
        "unique_speakers": len({m["speaker_id"] for m in manifest_records}),
        "dataset": "google/fleurs",
        "config": "te_in",
        "split": "test",
        "dataset_revision": FLEURS_REVISION,
        "license": LICENSE,
        "seed": args.seed,
        "selection_method": "seeded random sample",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PY