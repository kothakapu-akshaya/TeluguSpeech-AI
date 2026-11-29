#!/usr/bin/env python3
"""Build a small, speaker-diverse FLEURS Telugu evaluation subset.

This streams the official test archive and stops as soon as the selected
utterances have been extracted, so the full 270 MB test shard is never
downloaded. Selected audio is written under ``--data-root`` (outside Git);
the manifest and references are small text files that can be committed.

Selection rule (deterministic):
    Walk the official ``test.tsv`` in file order and take the first utterance
    of each new speaker until ``--limit`` utterances are selected.

Usage:
    PYTHONPATH=src python scripts/build_fleurs_subset.py \
        --data-root ~/.cache/teluguspeech-ai/eval \
        --out-prefix data/manifests/fleurs_te_in_test_subset12
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

import soundfile as sf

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


class BuildError(RuntimeError):
    pass


class CountingReader:
    def __init__(self, raw: Any) -> None:
        self.raw = raw
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        chunk = self.raw.read(size)
        self.bytes_read += len(chunk)
        return chunk


def fetch_tsv(data_root: Path, overwrite: bool) -> Path:
    path = data_root / "source" / "fleurs_te_in_test.tsv"
    if path.is_file() and not overwrite:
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
    parsed: list[dict[str, str]] = []
    for line_number, row in enumerate(rows, start=1):
        if len(row) < 7:
            continue
        sentence_id, filename, reference, normalized, _chars, speaker, gender = row[:7]
        if not filename.endswith(".wav") or not reference.strip():
            continue
        parsed.append(
            {
                "sentence_id": sentence_id,
                "filename": filename,
                "reference": reference,
                "speaker_id": speaker,
                "gender": gender,
                "line_number": str(line_number),
            }
        )
    if not parsed:
        raise BuildError(f"no usable rows in {path}")
    return parsed


def select_speaker_diverse(rows: list[dict[str, str]], limit: int) -> list[dict[str, str]]:
    selected: list[dict[str, str]] = []
    seen_speakers: set[str] = set()
    for row in rows:
        speaker = row["speaker_id"]
        if speaker in seen_speakers:
            continue
        seen_speakers.add(speaker)
        selected.append(row)
        if len(selected) >= limit:
            break
    if len(selected) < limit:
        raise BuildError(
            f"only {len(selected)} distinct speakers available, requested {limit}"
        )
    return selected


def extract_selected(
    selected: list[dict[str, str]],
    data_root: Path,
    max_transfer_mb: int,
) -> dict[str, dict[str, float]]:
    wanted = {row["filename"]: row for row in selected}
    audio_dir = ensure_dir(data_root / "audio")
    found: dict[str, dict[str, float]] = {}
    max_bytes = max_transfer_mb * 1_000_000

    print(f"streaming {TAR_URL}")
    request = urllib.request.Request(TAR_URL, headers={"User-Agent": "teluguspeech-ai"})
    response = urllib.request.urlopen(request, timeout=300)
    counter = CountingReader(response)
    try:
        with tarfile.open(fileobj=counter, mode="r|gz") as archive:
            for member in archive:
                if not (member.isfile() and member.name.endswith(".wav")):
                    continue
                name = Path(member.name).name
                if name not in wanted or name in found:
                    continue
                found[name] = _extract_member(archive, member, audio_dir, counter)
                print(
                    f"  [{len(found)}/{len(wanted)}] {name} "
                    f"{found[name]['duration_s']:.2f}s "
                    f"(transferred {counter.bytes_read / 1e6:.1f} MB)"
                )
                if len(found) == len(wanted):
                    break
                if counter.bytes_read > max_bytes:
                    raise BuildError(
                        f"transfer cap reached at {counter.bytes_read / 1e6:.1f} MB "
                        f"before all {len(wanted)} files were found"
                    )
    finally:
        response.close()

    missing = [name for name in wanted if name not in found]
    if missing:
        raise BuildError(f"archive did not contain selected files: {missing[:5]}")
    return found


def extract_archive_first(
    rows: list[dict[str, str]],
    data_root: Path,
    limit: int,
    max_transfer_mb: int,
) -> tuple[list[dict[str, str]], dict[str, dict[str, float]]]:
    """Take the first ``limit`` archive entries whose speakers are all distinct.

    This is a systematic sample of the pinned archive, not a random sample. It
    keeps transfer small (~one file per selected utterance) and is
    deterministic for a fixed archive revision.
    """
    by_filename = {row["filename"]: row for row in rows}
    audio_dir = ensure_dir(data_root / "audio")
    selected: list[dict[str, str]] = []
    found: dict[str, dict[str, float]] = {}
    seen_speakers: set[str] = set()
    max_bytes = max_transfer_mb * 1_000_000

    print(f"streaming {TAR_URL} (archive-order selection)")
    request = urllib.request.Request(TAR_URL, headers={"User-Agent": "teluguspeech-ai"})
    response = urllib.request.urlopen(request, timeout=300)
    counter = CountingReader(response)
    try:
        with tarfile.open(fileobj=counter, mode="r|gz") as archive:
            for member in archive:
                if not (member.isfile() and member.name.endswith(".wav")):
                    continue
                name = Path(member.name).name
                row = by_filename.get(name)
                if row is None or name in found:
                    continue
                if row["speaker_id"] in seen_speakers:
                    continue
                meta = _extract_member(archive, member, audio_dir, counter)
                selected.append(row)
                found[name] = meta
                seen_speakers.add(row["speaker_id"])
                print(
                    f"  [{len(selected)}/{limit}] {name} "
                    f"{meta['duration_s']:.2f}s "
                    f"(transferred {counter.bytes_read / 1e6:.1f} MB)"
                )
                if len(selected) >= limit:
                    break
                if counter.bytes_read > max_bytes:
                    raise BuildError(
                        f"transfer cap reached at {counter.bytes_read / 1e6:.1f} MB "
                        f"after {len(selected)}/{limit} files"
                    )
    finally:
        response.close()

    if len(selected) < limit:
        raise BuildError(
            f"archive scan ended after {len(selected)}/{limit} speaker-diverse files"
        )
    return selected, found


def _extract_member(
    archive: tarfile.TarFile,
    member: tarfile.TarInfo,
    audio_dir: Path,
    counter: CountingReader,
) -> dict[str, float]:
    handle = archive.extractfile(member)
    if handle is None:
        raise BuildError(f"cannot read archive member {member.name}")
    payload = handle.read()
    target = audio_dir / Path(member.name).name
    if not target.is_file():
        target.write_bytes(payload)
    info = sf.info(str(target))
    return {
        "duration_s": info.frames / float(info.samplerate),
        "sample_rate": float(info.samplerate),
        "channels": float(info.channels),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        default=str(Path.home() / ".cache" / "teluguspeech-ai" / "eval"),
        help="persistent location for downloaded source audio (never inside Git)",
    )
    parser.add_argument(
        "--out-prefix",
        default=str(ROOT / "data" / "manifests" / "fleurs_te_in_test_subset12"),
        help="manifest prefix; writes <prefix>.jsonl and <prefix>.references.jsonl",
    )
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--max-transfer-mb", type=int, default=100)
    parser.add_argument(
        "--strategy",
        choices=["archive-first", "speaker-diverse-tsv"],
        default="archive-first",
        help=(
            "archive-first: first N distinct-speaker entries in archive order (small transfer); "
            "speaker-diverse-tsv: first utterance per speaker in test.tsv order (may scan far)"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    if args.limit <= 0:
        raise SystemExit("--limit must be positive")

    data_root = ensure_dir(Path(args.data_root).expanduser())
    tsv_path = fetch_tsv(data_root, args.overwrite)
    rows = parse_rows(tsv_path)

    if args.strategy == "archive-first":
        selected, audio_meta = extract_archive_first(
            rows, data_root, args.limit, args.max_transfer_mb
        )
        selection_rule = (
            "first N archive entries with distinct speakers, archive order "
            "(systematic sample; not random)"
        )
    else:
        selected = select_speaker_diverse(rows, args.limit)
        audio_meta = extract_selected(selected, data_root, args.max_transfer_mb)
        selection_rule = "first utterance per distinct speaker in test.tsv order"

    manifest_records = []
    reference_records = []
    for rank, row in enumerate(selected):
        name = row["filename"]
        utt_id = f"fleurs_te_in_test_{Path(name).stem}"
        manifest_records.append(
            {
                "utt_id": utt_id,
                "audio_path": f"audio/{name}",
                "dataset": "google/fleurs",
                "config": "te_in",
                "split": "test",
                "license": LICENSE,
                "dataset_revision": FLEURS_REVISION,
                "duration_s": round(audio_meta[name]["duration_s"], 3),
                "speaker_id": row["speaker_id"],
                "gender": row["gender"],
                "selection_rank": rank,
                "notes": selection_rule,
            }
        )
        reference_records.append({"utt_id": utt_id, "reference": row["reference"]})

    prefix = Path(args.out_prefix)
    manifest_path = prefix.with_suffix(".jsonl")
    references_path = prefix.with_name(prefix.name + ".references.jsonl")
    if not args.overwrite and (manifest_path.exists() or references_path.exists()):
        raise SystemExit(
            f"refusing to overwrite existing {manifest_path} / {references_path}; "
            "pass --overwrite"
        )
    write_jsonl(manifest_path, manifest_records)
    write_jsonl(references_path, reference_records)

    summary = {
        "manifest": str(manifest_path),
        "references": str(references_path),
        "audio_root": str(data_root / "audio"),
        "utterances": len(manifest_records),
        "total_audio_s": round(sum(item["duration_s"] for item in audio_meta.values()), 2),
        "unique_speakers": len({row["speaker_id"] for row in selected}),
        "dataset": "google/fleurs",
        "config": "te_in",
        "split": "test",
        "dataset_revision": FLEURS_REVISION,
        "license": LICENSE,
        "selection_rule": selection_rule,
        "archive_bytes_expected": EXPECTED_TAR_BYTES,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
