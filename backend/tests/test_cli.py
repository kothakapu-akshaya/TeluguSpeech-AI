"""CLI behavior for manifest validation."""

from __future__ import annotations

import json

from teluguspeech.cli import main
from teluguspeech.io_utils import write_jsonl


def _record(utt_id: str, audio_path: str) -> dict:
    return {
        "utt_id": utt_id,
        "audio_path": audio_path,
        "dataset": "google/fleurs",
        "config": "te_in",
        "split": "test",
        "license": "CC-BY-4.0",
        "duration_s": 1.0,
    }


def test_validate_ok(tmp_path, capsys):
    manifest = tmp_path / "manifest.jsonl"
    refs = tmp_path / "refs.jsonl"
    write_jsonl(manifest, [_record("u1", "audio/u1.wav")])
    write_jsonl(refs, [{"utt_id": "u1", "reference": "ఒక వాక్యం"}])
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio" / "u1.wav").write_bytes(b"placeholder")

    code = main(
        [
            "validate",
            "--manifest",
            str(manifest),
            "--references",
            str(refs),
            "--data-root",
            str(tmp_path),
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["manifest"]["utterances"] == 1
    assert payload["missing_audio"] == 0


def test_validate_reports_missing_audio(tmp_path, capsys):
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, [_record("u1", "audio/u1.wav")])
    code = main(["validate", "--manifest", str(manifest), "--data-root", str(tmp_path)])
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["missing_audio"] == 1


def test_validate_rejects_reference_leak_in_manifest(tmp_path, capsys):
    manifest = tmp_path / "manifest.jsonl"
    row = _record("u1", "audio/u1.wav")
    row["reference"] = "చోరీ"
    write_jsonl(manifest, [row])
    code = main(["validate", "--manifest", str(manifest)])
    assert code == 1
    assert "unknown field" in capsys.readouterr().err
