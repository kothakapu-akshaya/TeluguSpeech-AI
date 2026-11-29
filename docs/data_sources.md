# Data sources and access audit (Stage 2B)

Audit date: **2026-10-23**. Commands used were read-only Hugging Face API and
HTTP metadata requests; no credentials were printed or stored.

## Summary

| Source | Status | Use in Stage 2B |
|---|---|---|
| `google/fleurs` (`te_in`) | Audited; CC-BY-4.0; public | Used for a 12-utterance validation subset |
| `ai4bharat/IndicVoices` | **Blocked**: gated, no token, HTTP 401 | Not used |
| OpenSLR SLR66 | Not downloaded or audited | Not used; contamination risk documented |
| Swecha Gonthuka | Excluded by project decision | Not used |
| CoSTA | Excluded from the public MVP | Not used |

No full dataset or full shard was downloaded. The FLEURS subset builder streams
the pinned test archive and stops as soon as the selected files are found; the
Stage 2B run transferred approximately **6.5 MB** of a 270 MB archive.

## FLEURS (`google/fleurs`)

| Field | Value |
|---|---|
| Repository | `google/fleurs` |
| Revision audited | `70bb2e84b976b7e960aa89f1c648e09c59f894dd` |
| Configuration / split | `te_in` / `test` |
| Licence (repository card) | CC-BY-4.0 |
| Test transcript file | `data/te_in/test.tsv`, 566,075 bytes |
| Test audio archive | `data/te_in/audio/test.tar.gz`, 270,257,144 bytes |
| Audio format | 16 kHz mono WAV (all 12 extracted files verified) |
| Usable test rows | 469 (3 of 472 rows have only 6 columns and were skipped) |
| Speakers in test | 195 |
| Unique reference sentences in test | 300 |
| Rows containing Latin characters | 67 |
| Rows containing ZWNJ/ZWJ | 68 |
| Dev rows / speakers / sentences | 311 / 171 / 140 |
| Test ∩ dev speakers | **130** |
| Test ∩ dev sentences | 0 |

The 12-utterance subset was selected with `scripts/build_fleurs_subset.py`
using the `archive-first` strategy: walk the pinned test archive and take the
first 12 entries whose speakers are distinct.

- This is a **systematic sample of archive order, not a random sample**.
- Transfer was 6.5 MB because only the selected members were extracted.
- Four of the twelve utterances
  (`10054709042905280078`, `10085601229183142282`,
  `10097262201978333927`, `1038171316850556262`) were also used in the Stage 2A
  smoke test. They are pipeline-validation samples, not held-out evidence.
- Manifest: `data/manifests/fleurs_te_in_test_subset12.jsonl`
  (SHA-256 `7b9e6bd1fa67f7cdc477585cca243c8bfaeafc7818e44d129d75d196caec2721`).
- References: `data/manifests/fleurs_te_in_test_subset12.references.jsonl`
  (SHA-256 `d57c4ef282fa0c768af290aa1b141a8cb056dc765a82364a9d3578800e664a38`).

Attribution: FLEURS, Google, CC-BY-4.0. The references are reproduced only as a
small, licensed evaluation excerpt; audio is not committed.

### Contamination and model-selection risk

The model card for `vasista22/whisper-telugu-small` lists FLEURS test among the
data used to evaluate the model. Therefore:

- FLEURS test is a **reported evaluation slice**, not a clean independent test
  set.
- The checkpoint may have been selected or tuned with knowledge of FLEURS test
  behaviour.
- The 12-utterance subset is too small and too systematically selected to
  support a benchmark claim.
- Results must not be compared with published numbers as if the conditions were
  identical.

## IndicVoices (`ai4bharat/IndicVoices`) — blocked

| Field | Value |
|---|---|
| Repository | `ai4bharat/IndicVoices` |
| Revision observed | `c96f9088f138cf89d419da7e8e643e1f05c00a87` |
| Gating | `gated: auto` |
| Licence metadata in API | `cc-by-4.0` |
| Telugu files | 62 (61 `train` shards + 1 `valid` shard) |
| Telugu total size | 33,525.6 MB (33.5 GB) |
| Telugu `valid` shard | `telugu/valid-00000-of-00001.parquet`, 345.5 MB |
| Unauthenticated access probe | HTTP 401 |
| Hugging Face token present | **No** (`get_token()` returned `None`; `HF_TOKEN` unset) |
| Dataset card / terms readable | **No** (gated; `README.md` returns an access-restricted message) |

The licence field above is repository metadata, not a terms review. Because the
dataset is gated and no authenticated account is configured, the applicable
terms, speaker consent conditions, and access agreement could not be verified.
The dataset path is therefore **stopped** at this stage.

To unblock it, the repository owner would need to accept the terms on the Hugging
Face website with their own account and configure a token outside the repository
(for example via `hf auth login` or an environment variable). No token should be
committed or pasted into a prompt.

## OpenSLR SLR66 — contamination risk

The model card lists OpenSLR SLR66 among the model authors' evaluation datasets.
SLR66 was **not downloaded or audited** in this stage. Any future result on SLR66
must not be described as independent or uncontaminated, because the checkpoint
authors may have used it for evaluation or selection.

## Excluded sources

- **Swecha Gonthuka**: excluded from the public MVP by project decision. Not
  audited or downloaded in this stage.
- **CoSTA**: excluded from the public MVP by project decision. Genuine
  conversational Telugu–English code-switched evaluation data therefore remains
  unavailable in this repository.

## Commands used for the audit

```bash
# Dataset metadata and file lists (no authentication).
curl -sS https://huggingface.co/api/datasets/ai4bharat/IndicVoices
curl -sS https://huggingface.co/api/datasets/ai4bharat/IndicVoices/tree/main/telugu
curl -sS https://huggingface.co/api/datasets/google/fleurs

# Gated-access probe: unauthenticated request for one Telugu shard.
curl -sS -o /dev/null -w '%{http_code}\n' -I \
  https://huggingface.co/datasets/ai4bharat/IndicVoices/resolve/main/telugu/valid-00000-of-00001.parquet

# Check for a configured token without printing it.
~/.venvs/teluguspeech-ai/bin/python - <<'PY'
from huggingface_hub import get_token
print(get_token() is not None)
PY

# FLEURS transcript statistics (local copy of the pinned test.tsv).
# See docs/reproducibility.md for the subset build command.
```
