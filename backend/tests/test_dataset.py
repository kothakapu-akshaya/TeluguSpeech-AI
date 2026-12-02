"""Independent evaluation dataset preparation and validation tests.

All fixtures are synthetic recordings and placeholder Telugu text created in
temporary directories. No participant data is used.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import soundfile as sf

from teluguspeech.cli import main
from teluguspeech.config import NormalizationConfig
from teluguspeech.dataset import (
    DatasetError,
    freeze_dataset,
    load_source_metadata,
    prepare_dataset,
    validate_prepared_dataset,
)
from teluguspeech.io_utils import read_jsonl, sha256_file, write_jsonl
from teluguspeech.manifest import load_manifest, load_references, missing_audio
from teluguspeech.score import run_score


def _write_audio(path, frequency=220.0, duration=0.5, sample_rate=16000):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(sample_rate * duration)) / sample_rate
    samples = (0.2 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    sf.write(str(path), samples, sample_rate, subtype="FLOAT")
    return path


def _base_rows():
    return [
        {
            "utt_id": "U001",
            "audio_path": "SPK01/U001.wav",
            "speaker_id": "SPK01",
            "split": "dev",
            "category": "clean",
            "reference": "ఉదయాన్నే నడక మంచిది.",
        },
        {
            "utt_id": "U002",
            "audio_path": "SPK01/U002.wav",
            "speaker_id": "SPK01",
            "split": "dev",
            "category": "conversational",
            "reference": "మా ఊరిలో వర్షం బాగా కురుస్తోంది.",
        },
        {
            "utt_id": "U003",
            "audio_path": "SPK02/U003.wav",
            "speaker_id": "SPK02",
            "split": "dev",
            "category": "mixed",
            "reference": "నేను online meeting కి సిద్ధమవుతున్నాను.",
            "expected_english_tokens": ["online", "meeting"],
        },
        {
            "utt_id": "U004",
            "audio_path": "SPK01/U004.wav",
            "speaker_id": "SPK01",
            "split": "heldout",
            "category": "clean",
            "reference": "పుస్తకాలు చదవడం జ్ఞానాన్ని పెంచుతుంది.",
        },
        {
            "utt_id": "U005",
            "audio_path": "SPK02/U005.wav",
            "speaker_id": "SPK02",
            "split": "heldout",
            "category": "conversational",
            "reference": "రైలు ఆలస్యంగా వచ్చింది.",
        },
        {
            "utt_id": "U006",
            "audio_path": "SPK02/U006.wav",
            "speaker_id": "SPK02",
            "split": "heldout",
            "category": "mixed",
            "reference": "దుకాణంలో UPI ద్వారా చెల్లించాను.",
            "expected_english_tokens": ["UPI"],
        },
    ]


@pytest.fixture
def dataset_env(tmp_path):
    audio_root = tmp_path / "audio"
    rows = _base_rows()
    for index, row in enumerate(rows, start=1):
        _write_audio(audio_root / row["audio_path"], frequency=180.0 + 40 * index)
    metadata = tmp_path / "metadata.jsonl"
    write_jsonl(metadata, rows)
    return {
        "root": tmp_path,
        "audio_root": audio_root,
        "metadata": metadata,
        "rows": rows,
    }


def _prepare(env, out_name="prepared", **overrides):
    out_dir = env["root"] / out_name
    options = {
        "manifest_path": out_dir / "manifest.jsonl",
        "references_path": out_dir / "references.jsonl",
        "integrity_path": out_dir / "integrity.json",
        "dataset": "teluguspeech/independent",
        "config": "v1",
        "license_id": "CC-BY-4.0",
    }
    options.update(overrides)
    return prepare_dataset(env["metadata"], env["audio_root"], **options)


def _rewrite_metadata(env, rows):
    write_jsonl(env["metadata"], rows)
    env["rows"] = rows


def test_valid_preparation_writes_separate_artifacts(dataset_env):
    prepared = _prepare(dataset_env)

    manifest = load_manifest(prepared.manifest_path)
    references = load_references(prepared.references_path)
    assert len(manifest) == 6
    assert set(references) == {record.utt_id for record in manifest}
    assert all("reference" not in row for row in read_jsonl(prepared.manifest_path))
    assert missing_audio(manifest, dataset_env["audio_root"]) == []
    assert manifest[0].category in {"clean", "conversational", "mixed"}

    reference_rows = {row["utt_id"]: row for row in read_jsonl(prepared.references_path)}
    assert reference_rows["U003"]["expected_english_tokens"] == ["online", "meeting"]

    integrity = json.loads(prepared.integrity_path.read_text(encoding="utf-8"))
    assert integrity["structurally_valid"] is True
    assert integrity["frozen"] is False
    assert integrity["attestation"]["consent_verified"] is False
    assert integrity["statistics"]["utterances"] == 6
    assert integrity["statistics"]["speakers"] == 2
    assert integrity["statistics"]["splits"] == {"dev": 3, "heldout": 3}
    assert integrity["statistics"]["categories"] == {
        "clean": 2,
        "conversational": 2,
        "mixed": 2,
    }
    assert integrity["statistics"]["duration_s"]["min"] > 0
    assert len(integrity["audio"]) == 6


def test_preparation_is_deterministic(dataset_env):
    first = _prepare(dataset_env, "first")
    second = _prepare(dataset_env, "second")

    for name in ("manifest.jsonl", "references.jsonl", "integrity.json"):
        assert (first.integrity_path.parent / name).read_bytes() == (
            second.integrity_path.parent / name
        ).read_bytes()


def test_manifest_is_compatible_with_scoring(dataset_env):
    prepared = _prepare(dataset_env)
    references = read_jsonl(prepared.references_path)
    predictions = prepared.integrity_path.parent / "predictions.jsonl"
    write_jsonl(
        predictions,
        [{"utt_id": row["utt_id"], "hypothesis": row["reference"]} for row in references],
    )

    result = run_score(
        predictions,
        prepared.references_path,
        prepared.integrity_path.parent / "metrics.json",
        NormalizationConfig(),
    )
    assert result["corpus"]["utterances"] == 6
    assert result["corpus"]["wer"] == 0.0
    assert result["corpus"]["cer"] == 0.0


def test_validation_reports_structural_and_attestation_states(dataset_env):
    prepared = _prepare(dataset_env)
    report = validate_prepared_dataset(prepared.integrity_path, dataset_env["audio_root"])

    assert report["ok"] is True
    assert report["structurally_valid"] is True
    assert report["frozen"] is False
    assert report["consent_and_provenance_verified"] is False
    assert report["approved_for_evaluation"] is False
    assert report["evaluation_ready"] is False
    assert report["audio_files_verified"] == 6
    assert report["statistics"]["utterances"] == 6


def test_freeze_records_explicit_attestations(dataset_env):
    prepared = _prepare(dataset_env)
    report = freeze_dataset(
        prepared.integrity_path,
        dataset_env["audio_root"],
        consent_verified=True,
        provenance_verified=True,
        approve_for_evaluation=True,
    )
    assert report["frozen"] is True
    assert report["evaluation_ready"] is True

    checked = validate_prepared_dataset(prepared.integrity_path, dataset_env["audio_root"])
    assert checked["frozen"] is True
    assert checked["consent_and_provenance_verified"] is True
    assert checked["approved_for_evaluation"] is True
    assert checked["evaluation_ready"] is True


def test_approval_requires_consent_and_provenance(dataset_env):
    prepared = _prepare(dataset_env)
    with pytest.raises(DatasetError, match="consent and provenance"):
        freeze_dataset(
            prepared.integrity_path,
            dataset_env["audio_root"],
            consent_verified=True,
            provenance_verified=False,
            approve_for_evaluation=True,
        )


def test_duplicate_utterance_identifier_is_rejected(dataset_env):
    rows = copy.deepcopy(dataset_env["rows"])
    duplicate = copy.deepcopy(rows[0])
    duplicate["audio_path"] = "SPK02/U003.wav"
    duplicate["reference"] = "వేరే వాక్యం."
    rows.append(duplicate)
    _rewrite_metadata(dataset_env, rows)

    with pytest.raises(DatasetError, match="duplicate utt_id"):
        _prepare(dataset_env)


def test_exact_duplicate_audio_is_rejected(dataset_env):
    rows = copy.deepcopy(dataset_env["rows"])
    rows[1]["audio_path"] = rows[0]["audio_path"]
    _rewrite_metadata(dataset_env, rows)

    with pytest.raises(DatasetError, match="duplicate audio"):
        _prepare(dataset_env)


def test_cross_split_normalised_reference_overlap_is_rejected(dataset_env):
    rows = copy.deepcopy(dataset_env["rows"])
    rows[3]["reference"] = "మా ఊరిలో వర్షం బాగా కురుస్తోంది"
    _rewrite_metadata(dataset_env, rows)

    with pytest.raises(DatasetError, match="normalised reference overlap"):
        _prepare(dataset_env)


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda row: row.pop("reference"), "missing required field"),
        (lambda row: row.update(category="singing"), "category"),
        (lambda row: row.update(split="train"), "split"),
        (lambda row: row.update(utt_id="bad id"), "utt_id"),
        (lambda row: row.update(expected_english_tokens="online"), "expected_english_tokens"),
        (lambda row: row.update(extra_field="unexpected"), "unknown field"),
    ],
)
def test_invalid_metadata_is_rejected(dataset_env, mutation, message):
    rows = copy.deepcopy(dataset_env["rows"])
    mutation(rows[0])
    _rewrite_metadata(dataset_env, rows)

    with pytest.raises(DatasetError, match=message):
        _prepare(dataset_env)


def test_missing_audio_is_rejected(dataset_env):
    (dataset_env["audio_root"] / "SPK01/U001.wav").unlink()
    with pytest.raises(DatasetError, match="not found"):
        _prepare(dataset_env)


def test_corrupt_and_empty_audio_are_rejected(dataset_env):
    (dataset_env["audio_root"] / "SPK01/U001.wav").write_bytes(b"not audio")
    with pytest.raises(DatasetError, match="unreadable or empty audio"):
        _prepare(dataset_env)


@pytest.mark.parametrize(
    "audio_path",
    ["../escape.wav", "/absolute.wav", "SPK01/../../escape.wav", "SPK01/U001.txt"],
)
def test_unsafe_audio_paths_are_rejected(dataset_env, audio_path):
    rows = copy.deepcopy(dataset_env["rows"])
    rows[0]["audio_path"] = audio_path
    _rewrite_metadata(dataset_env, rows)

    with pytest.raises(DatasetError, match="audio_path"):
        _prepare(dataset_env)


def test_symlinked_audio_file_is_rejected(dataset_env):
    real = dataset_env["audio_root"] / "SPK01/U001.wav"
    link = dataset_env["audio_root"] / "SPK01/link.wav"
    link.symlink_to(real)
    rows = copy.deepcopy(dataset_env["rows"])
    rows[0]["audio_path"] = "SPK01/link.wav"
    _rewrite_metadata(dataset_env, rows)

    with pytest.raises(DatasetError, match="symlink"):
        _prepare(dataset_env)


def test_symlinked_audio_directory_is_rejected(dataset_env):
    link_dir = dataset_env["audio_root"] / "linked"
    link_dir.symlink_to(dataset_env["audio_root"] / "SPK01")
    rows = copy.deepcopy(dataset_env["rows"])
    rows[0]["audio_path"] = "linked/U001.wav"
    _rewrite_metadata(dataset_env, rows)

    with pytest.raises(DatasetError, match="symlink"):
        _prepare(dataset_env)


def test_output_collision_is_rejected_without_overwrite(dataset_env):
    _prepare(dataset_env)
    with pytest.raises(DatasetError, match="output already exists"):
        _prepare(dataset_env)


def test_output_cannot_alias_source_metadata(dataset_env):
    with pytest.raises(DatasetError, match="aliases the source metadata"):
        prepare_dataset(
            dataset_env["metadata"],
            dataset_env["audio_root"],
            manifest_path=dataset_env["metadata"],
            references_path=dataset_env["root"] / "references.jsonl",
            integrity_path=dataset_env["root"] / "integrity.json",
            dataset="teluguspeech/independent",
            config="v1",
            license_id="CC-BY-4.0",
        )


def test_frozen_integrity_cannot_be_overwritten(dataset_env):
    prepared = _prepare(dataset_env)
    freeze_dataset(
        prepared.integrity_path,
        dataset_env["audio_root"],
        consent_verified=True,
        provenance_verified=True,
        approve_for_evaluation=True,
    )

    with pytest.raises(DatasetError, match="frozen"):
        _prepare(dataset_env, overwrite=True)
    with pytest.raises(DatasetError, match="already frozen"):
        freeze_dataset(
            prepared.integrity_path,
            dataset_env["audio_root"],
            consent_verified=True,
            provenance_verified=True,
            approve_for_evaluation=True,
        )


def test_manifest_tampering_is_detected(dataset_env):
    prepared = _prepare(dataset_env)
    with prepared.manifest_path.open("a", encoding="utf-8") as handle:
        handle.write("\n")

    with pytest.raises(DatasetError, match="SHA-256 mismatch"):
        validate_prepared_dataset(prepared.integrity_path, dataset_env["audio_root"])


def test_reference_tampering_is_detected(dataset_env):
    prepared = _prepare(dataset_env)
    rows = read_jsonl(prepared.references_path)
    rows[0]["reference"] = "మార్చబడిన వాక్యం."
    write_jsonl(prepared.references_path, rows)

    with pytest.raises(DatasetError, match="SHA-256 mismatch"):
        validate_prepared_dataset(prepared.integrity_path, dataset_env["audio_root"])


def test_audio_tampering_is_detected(dataset_env):
    prepared = _prepare(dataset_env)
    _write_audio(
        dataset_env["audio_root"] / "SPK01/U001.wav",
        frequency=999.0,
        duration=0.5,
    )

    with pytest.raises(DatasetError, match="audio SHA-256 mismatch"):
        validate_prepared_dataset(prepared.integrity_path, dataset_env["audio_root"])


def test_source_metadata_hash_is_checked_when_supplied(dataset_env):
    prepared = _prepare(dataset_env)
    rows = copy.deepcopy(dataset_env["rows"])
    rows[0]["notes"] = "changed after preparation"
    _rewrite_metadata(dataset_env, rows)

    with pytest.raises(DatasetError, match="source metadata SHA-256 mismatch"):
        validate_prepared_dataset(
            prepared.integrity_path,
            dataset_env["audio_root"],
            metadata_path=dataset_env["metadata"],
        )


def test_manifest_reference_id_mismatch_is_rejected(dataset_env):
    prepared = _prepare(dataset_env)
    rows = read_jsonl(prepared.references_path)
    write_jsonl(prepared.references_path, rows[:-1])

    integrity = json.loads(prepared.integrity_path.read_text(encoding="utf-8"))
    integrity["artifacts"]["references"]["sha256"] = sha256_file(
        prepared.references_path
    )
    prepared.integrity_path.write_text(
        json.dumps(integrity, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetError, match="ID mismatch"):
        validate_prepared_dataset(prepared.integrity_path, dataset_env["audio_root"])


def test_minimum_speaker_and_category_requirements(dataset_env):
    with pytest.raises(DatasetError, match="at least 3 required"):
        _prepare(dataset_env, min_speakers=3)
    with pytest.raises(DatasetError, match="unknown required categories"):
        _prepare(dataset_env, require_categories=("clean", "noise"))

    rows = copy.deepcopy(dataset_env["rows"])
    for row in rows:
        row["category"] = "clean"
    _rewrite_metadata(dataset_env, rows)
    with pytest.raises(DatasetError, match="missing required category"):
        _prepare(dataset_env)


def test_load_source_metadata_rejects_symlink(dataset_env, tmp_path):
    link = tmp_path / "metadata-link.jsonl"
    link.symlink_to(dataset_env["metadata"])
    with pytest.raises(DatasetError, match="symlink"):
        load_source_metadata(link)


def test_cli_prepare_validate_and_freeze(dataset_env, capsys):
    out_dir = dataset_env["root"] / "cli"
    prepare_args = [
        "dataset-prepare",
        "--metadata",
        str(dataset_env["metadata"]),
        "--audio-root",
        str(dataset_env["audio_root"]),
        "--dataset",
        "teluguspeech/independent",
        "--dataset-config",
        "v1",
        "--license",
        "CC-BY-4.0",
        "--manifest-out",
        str(out_dir / "manifest.jsonl"),
        "--references-out",
        str(out_dir / "references.jsonl"),
        "--integrity-out",
        str(out_dir / "integrity.json"),
    ]
    assert main(prepare_args) == 0
    prepare_output = json.loads(capsys.readouterr().out)
    assert prepare_output["structurally_valid"] is True

    assert (
        main(
            [
                "dataset-validate",
                "--integrity",
                str(out_dir / "integrity.json"),
                "--audio-root",
                str(dataset_env["audio_root"]),
            ]
        )
        == 0
    )
    validate_output = json.loads(capsys.readouterr().out)
    assert validate_output["structurally_valid"] is True
    assert validate_output["evaluation_ready"] is False

    assert (
        main(
            [
                "dataset-freeze",
                "--integrity",
                str(out_dir / "integrity.json"),
                "--audio-root",
                str(dataset_env["audio_root"]),
                "--consent-verified",
                "--provenance-verified",
                "--approve-for-evaluation",
            ]
        )
        == 0
    )
    freeze_output = json.loads(capsys.readouterr().out)
    assert freeze_output["evaluation_ready"] is True
