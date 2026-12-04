# Independent Evaluation Dataset Preparation

This page describes the reusable `dataset-prepare`, `dataset-validate` and
`dataset-freeze` commands. They convert a private metadata file plus external
recordings into the manifest-driven inputs used by `predict` and `score`.

No participant data, audio, references or dataset-specific statistics belong in
this repository. The commands below operate only on explicit external paths.

## 1. Inputs

The source metadata is a private JSONL file with one object per utterance:

| Field | Required | Rules |
|---|---|---|
| `utt_id` | yes | Unique identifier; letters, digits, `.`, `_`, `-` |
| `audio_path` | yes | Relative POSIX path under the audio root; no `..`, absolute paths or symlinks |
| `speaker_id` | yes | Pseudonymous speaker identifier |
| `split` | yes | `dev` or `heldout` |
| `category` | yes | `clean`, `conversational` or `mixed` |
| `reference` | yes | Verbatim transcript of the actual audio |
| `expected_english_tokens` | no | List of English words or phrases expected in a mixed utterance |
| `notes` | no | Short non-identifying production note |

Audio may be `.wav`, `.flac`, `.ogg`, `.mp3` or `.m4a`. Duration is read from the
decoded audio, not trusted from metadata.

## 2. Prepare

```bash
PYTHONPATH=backend/src python -m teluguspeech.cli dataset-prepare \
  --metadata /external/dataset/metadata/metadata.jsonl \
  --audio-root /external/dataset/audio \
  --dataset <dataset-identifier> \
  --dataset-config <config-label> \
  --license <license-identifier> \
  --manifest-out /external/dataset/prepared/manifest.jsonl \
  --references-out /external/dataset/prepared/references.jsonl \
  --integrity-out /external/dataset/prepared/integrity.json \
  --min-utterances 1 --min-speakers 1
```

The three output files must share one directory. Existing outputs are refused
unless `--overwrite` is supplied, and a frozen integrity record is never
overwritten. All inputs are validated before any output is written.

The command performs these checks:

- required metadata fields, allowed values and unique utterance identifiers;
- relative audio paths, supported suffixes, no path traversal and no symlinks;
- missing, undecodable, empty or non-finite audio;
- exact duplicate audio by SHA-256 content hash;
- exact normalised reference overlap between `dev` and `heldout`;
- both splits present, required categories present, minimum utterance/speaker
  counts;
- output collision and source-metadata aliasing protection.

Reference text is written only to the references file. The manifest contains no
reference field and remains compatible with `predict`.

## 3. Validate

```bash
PYTHONPATH=backend/src python -m teluguspeech.cli dataset-validate \
  --integrity /external/dataset/prepared/integrity.json \
  --audio-root /external/dataset/audio \
  --metadata /external/dataset/metadata/metadata.jsonl \
  --min-utterances 1 --min-speakers 1
```

Validation rebuilds the dataset from the manifest and references, re-decodes
every recording, recomputes durations and hashes, reruns duplicate and
cross-split overlap checks, and compares the result with the stored integrity
record. A modified manifest, references file, audio file or statistics record
fails loudly. Passing `--metadata` also verifies the source metadata hash.

The JSON report separates three states:

- `structurally_valid`: schema, audio, split and integrity checks passed;
- `consent_and_provenance_verified`: explicit owner attestation was recorded;
- `approved_for_evaluation`: explicit owner approval was recorded.

`evaluation_ready` is true only when all three are true and the record is frozen.
Consent is never inferred from file presence.

## 4. Freeze

```bash
PYTHONPATH=backend/src python -m teluguspeech.cli dataset-freeze \
  --integrity /external/dataset/prepared/integrity.json \
  --audio-root /external/dataset/audio \
  --metadata /external/dataset/metadata/metadata.jsonl \
  --min-utterances 1 --min-speakers 1 \
  --consent-verified --provenance-verified --approve-for-evaluation
```

Freezing validates the dataset first, records the supplied attestations and
marks the integrity record frozen. A frozen record cannot be overwritten by
`dataset-prepare` or frozen a second time. Approving a dataset without both
consent and provenance attestations fails.

## 5. Output artifacts

| File | Contents |
|---|---|
| `manifest.jsonl` | Transcript-free rows compatible with `teluguspeech validate` and `predict` |
| `references.jsonl` | Private references, optionally with expected English tokens |
| `integrity.json` | Source metadata hash, manifest/reference hashes, per-audio hashes and durations, statistics, attestation and freeze state |

Manifest rows add an optional `category` field to the existing schema. Existing
manifests remain valid and the field is optional.

## 6. Feeding later evaluation

After preparation, use the normal pipeline:

```bash
PYTHONPATH=backend/src python -m teluguspeech.cli predict \
  --config backend/configs/baseline.json \
  --manifest /external/dataset/prepared/manifest.jsonl \
  --data-root /external/dataset/audio \
  --out /external/dataset/runs/raw

PYTHONPATH=backend/src python -m teluguspeech.cli score \
  --config backend/configs/baseline.json \
  --predictions /external/dataset/runs/raw/predictions.jsonl \
  --references /external/dataset/prepared/references.jsonl \
  --out /external/dataset/runs/metrics.json \
  --run-meta /external/dataset/runs/raw/run_meta.json
```

`predict` never receives the references path. The manifest's `category`,
`speaker_id`, `split` and `duration_s` fields support later grouping by speech
category, speaker and duration. Exact duplicate and normalised-overlap checks are
structural only; they do not prove semantic non-overlap or establish independence
from model training data.
