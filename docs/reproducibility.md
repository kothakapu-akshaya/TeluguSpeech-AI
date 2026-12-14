# Reproducibility

## Publication scope

Frozen evaluation manifests and reference transcripts are retained in owner-managed
local evidence storage and excluded from this publication pending redistribution
review. Commands below that reference `data/manifests/*.jsonl` require
owner-supplied local copies placed there; they document the verified methodology
but cannot be reproduced from the published repository alone.

## Host and environment

| Item | Value |
|---|---|
| Host | Debian Linux, CPU-only inference |
| Python | 3.13.5 (`~/.venvs/teluguspeech-ai/bin/python`) |
| Virtualenv | `~/.venvs/teluguspeech-ai`, created with `--system-site-packages` |
| Torch | 2.11.0+cu130 (CPU tensors only) |
| Transformers | 5.5.0 |
| Tokenizers | 0.22.2 |
| NumPy | 2.5.2 |
| soundfile | 0.14.0 |
| huggingface-hub | 1.27.0 |
| safetensors | 0.8.0 |
| pytest (dev) | 8.4.2 |
| jiwer (dev, tests only) | 4.0.0 |
| ruff (dev) | 0.14.3 |
| Torch threads used | 4 |

The venv has `include-system-site-packages = true`, so `torch`, `transformers`,
and `numpy` are resolved from `~/.local/lib/python3.13/site-packages`.
`pytest`, `jiwer`, `ruff`, and `soundfile` are installed in the venv itself. No
global package was upgraded or removed.

Dependency changes made in Stage 2B: only the development tools
`pytest==8.4.2`, `jiwer==4.0.0`, and `ruff==0.14.3` were installed into the venv.
Runtime dependencies are unchanged from Stage 2A. Stage 3 added no dependencies
and did not change the global Python environment.

### Dependency compatibility check

- A confirmed original-environment issue is NumPy 2.5.2 with SciPy 1.15.3:
  SciPy requires NumPy `>=1.23.5,<2.5`. The original ASR environment also
  reports `pip check` consistency conflicts; neither original environment was
  changed during this investigation.
- A disposable ASR environment passed with NumPy 2.4.4, SciPy 1.15.3,
  Torch 2.11.0, Transformers 5.5.0, pytest 8.4.2, Jiwer 4.0.0 and Ruff
  0.14.14: 272 backend tests passed, `uv pip check` was clean, and a synthetic
  local ASR smoke inference completed using the pinned Whisper snapshot.
- The translation environment remains at NumPy 2.5.5, Torch 2.15.0+cpu,
  Transformers 4.38.2 and the validated package set above; `uv pip check`
  reports all 59 packages compatible. No candidate translation upgrade was
  adopted because compatibility and advisory remediation were not established
  without replacing pinned model behavior.
- Backend dependency declarations now limit NumPy to `>=1.26,<2.5` to avoid
  the confirmed SciPy incompatibility.

## Model

| Item | Value |
|---|---|
| Model | `vasista22/whisper-telugu-small` |
| Pinned revision | `717212f9c4c16a78a86ddcb98f93c7f73ef8a5cc` |
| Cache | `~/.cache/huggingface/hub/models--vasista22--whisper-telugu-small` |
| Cache size | 1.9 GB |
| Cached weights | `pytorch_model.bin` (no `model.safetensors` in this snapshot) |
| Parameters | 241,734,912 |
| Loading mode | `local_files_only=true` |
| Device / dtype | `cpu` / `float32` |
| Decoding | greedy (`num_beams=1`, `do_sample=false`), `use_cache=true` |
| Token cap | `max_new_tokens=440` |
| Language/task prompt | `processor.get_decoder_prompt_ids(language="te", task="transcribe")` → `[[1, 50299], [2, 50359], [3, 50363]]` |

The decoder prompt is applied through `forced_decoder_ids`, not through
`generate(language=..., task=...)`. With Transformers 5.5 the latter fails for
this checkpoint because its `generation_config.json` predates `lang_to_id`.
This is the same recipe verified in Stage 2A.

## Artifacts and hashes

Local evaluation artifacts (owner-supplied, Git-ignored, not published):

| File | SHA-256 |
|---|---|
| `configs/baseline.json` | `3d5cdea061b45c1de279bcec81071f543033a53d2363c5af0cd06064dc86d8cc` |
| `data/manifests/fleurs_te_in_test_subset12.jsonl` | `7b9e6bd1fa67f7cdc477585cca243c8bfaeafc7818e44d129d75d196caec2721` |
| `data/manifests/fleurs_te_in_test_subset12.references.jsonl` | `d57c4ef282fa0c768af290aa1b141a8cb056dc765a82364a9d3578800e664a38` |

Run directory (`~/.cache/teluguspeech-ai/runs/stage2b_baseline_subset12/`):

| File | SHA-256 |
|---|---|
| `predictions.jsonl` | `6095c497961d182f3076353a8dabc0edb57cf66c5b33292ac01498fa73fb5412` |
| `run_meta.json` | `ba0dbacea42b7eaafebe21e3e6c89fcf03283eba1d11048055adbf456187c80e` |
| `run_summary.json` | `f3d798f7481897cc71c5a87c80389c91db10ba7186118ec9e05f6f130221c43e` |
| `metrics.json` | `7e8317e689500a90ebbd6a30b9bc86310766ad4c47391f3480a0ea9b858b94f4` |

Run identifier: config fingerprint
`4f07f382e6c7e6ec350f938cca976f256179a74945ce077e2dc2e711b2583b3d`.

Stage 3 artifacts (`~/.cache/teluguspeech-ai/runs/stage3_correction_subset12/`):

| File | SHA-256 |
|---|---|
| `predictions_corrected.jsonl` | `5d9deea965fbcbfd928caf2b6314b5427ba2bb338e79d914519f979b903f5714` |
| `predictions_corrected.meta.json` | `8e60e99c64e4032b62d941e620bba2b0f6bb7b794075dce6f0e090799a589543` |
| `metrics_compare.json` | `bb8d1b159eebffbaf1781d3c9261a9cb12ca98a8dc19c04523d571dbc0f5e65f` |

Correction identity: version `stage3-format-v1`, fingerprint
`b9a662ce43ddb8563240868ff3abe6d1937ca1a7836774e4b56c0afc80483d58`.
The source Stage 2B predictions SHA-256 remains
`6095c497961d182f3076353a8dabc0edb57cf66c5b33292ac01498fa73fb5412`;
correction wrote a new artifact rather than modifying it.

## Data layout

```
~/.cache/teluguspeech-ai/eval/
├── source/fleurs_te_in_test.tsv      # pinned transcript file (566 KB)
└── audio/                            # extracted WAVs (12 used; 12 MB total root)
```

The data root is outside Git. `data/manifests/*.jsonl` store `audio_path` values
relative to this root (`audio/<file>.wav`).

## Exact commands

All commands run from the repository root.

### 1. Build the FLEURS subset (already done)

```bash
PYTHONPATH=src ~/.venvs/teluguspeech-ai/bin/python scripts/build_fleurs_subset.py \
  --strategy archive-first \
  --limit 12 \
  --max-transfer-mb 100 \
  --data-root ~/.cache/teluguspeech-ai/eval \
  --out-prefix data/manifests/fleurs_te_in_test_subset12
```

Sources are pinned to FLEURS revision
`70bb2e84b976b7e960aa89f1c648e09c59f894dd`:

- transcript: `data/te_in/test.tsv`
- audio: `data/te_in/audio/test.tar.gz` (streamed, not fully downloaded)

The script refuses to overwrite existing manifests unless `--overwrite` is
passed.

### 2. Validate the manifest and references

```bash
PYTHONPATH=src ~/.venvs/teluguspeech-ai/bin/python -m teluguspeech.cli validate \
  --manifest data/manifests/fleurs_te_in_test_subset12.jsonl \
  --references data/manifests/fleurs_te_in_test_subset12.references.jsonl \
  --data-root ~/.cache/teluguspeech-ai/eval
```

### 3. Run baseline inference

```bash
PYTHONPATH=src ~/.venvs/teluguspeech-ai/bin/python -m teluguspeech.cli predict \
  --config configs/baseline.json \
  --manifest data/manifests/fleurs_te_in_test_subset12.jsonl \
  --data-root ~/.cache/teluguspeech-ai/eval \
  --out ~/.cache/teluguspeech-ai/runs/stage2b_baseline_subset12
```

### 4. Resume after an interruption

The Stage 2B run was interrupted by a machine/server restart after 8 of 12
utterances. It was continued with:

```bash
PYTHONPATH=src ~/.venvs/teluguspeech-ai/bin/python -m teluguspeech.cli predict \
  --config configs/baseline.json \
  --manifest data/manifests/fleurs_te_in_test_subset12.jsonl \
  --data-root ~/.cache/teluguspeech-ai/eval \
  --out ~/.cache/teluguspeech-ai/runs/stage2b_baseline_subset12 \
  --resume
```

Resume is accepted only if the config fingerprint and manifest SHA-256 match. A
re-run with no pending utterances rewrites the summary from the existing
predictions without loading the model. For the Stage 2B run, that earlier no-op
resume is why `run_meta.json` no longer contains a `model` block. Model identity
is still consistently recorded in every prediction row; Stage 3 validates it
from there and marks `model_metadata_present: false` in its sidecar rather than
fabricating metadata.

### 5. Score written hypotheses

```bash
PYTHONPATH=src ~/.venvs/teluguspeech-ai/bin/python -m teluguspeech.cli score \
  --config configs/baseline.json \
  --predictions ~/.cache/teluguspeech-ai/runs/stage2b_baseline_subset12/predictions.jsonl \
  --references data/manifests/fleurs_te_in_test_subset12.references.jsonl \
  --out ~/.cache/teluguspeech-ai/runs/stage2b_baseline_subset12/metrics.json \
  --run-meta ~/.cache/teluguspeech-ai/runs/stage2b_baseline_subset12/run_meta.json
```

### 6. Tests and lint

```bash
cd backend && ~/.venvs/teluguspeech-ai/bin/python -m pytest
cd backend && ~/.venvs/teluguspeech-ai/bin/python -m ruff check src tests app.py
~/.venvs/teluguspeech-ai/bin/python -m compileall -q src tests scripts
git diff --check
git status --short
```

Final validation on 2026-12-14 recorded **531** tracked backend tests passing, **93** frontend
tests passing in 11 files, tracked-code Ruff clean, `tsc --noEmit` clean, `vite build` successful,
and `git diff --check` clean. The private WP3/WP4 research test modules (kept outside the
repository in owner-managed private research storage) were excluded from the release count because
they require optional research dependencies (for example `pyarrow`) that are not part of the
application. No CI workflows exist; these are local validation results.

### 7. Stage 3 correction and comparison

These commands read the Stage 2B predictions but write only to the Stage 3
directory:

```bash
PYTHONPATH=src ~/.venvs/teluguspeech-ai/bin/python -m teluguspeech.cli correct \
  --predictions ~/.cache/teluguspeech-ai/runs/stage2b_baseline_subset12/predictions.jsonl \
  --manifest data/manifests/fleurs_te_in_test_subset12.jsonl \
  --run-meta ~/.cache/teluguspeech-ai/runs/stage2b_baseline_subset12/run_meta.json \
  --out ~/.cache/teluguspeech-ai/runs/stage3_correction_subset12/predictions_corrected.jsonl

PYTHONPATH=src ~/.venvs/teluguspeech-ai/bin/python -m teluguspeech.cli compare \
  --predictions ~/.cache/teluguspeech-ai/runs/stage3_correction_subset12/predictions_corrected.jsonl \
  --references data/manifests/fleurs_te_in_test_subset12.references.jsonl \
  --config configs/baseline.json \
  --out ~/.cache/teluguspeech-ai/runs/stage3_correction_subset12/metrics_compare.json
```

The first command writes a correction sidecar next to the corrected predictions
by default. Both commands exit non-zero on malformed, missing, or mismatched
rows. In this run, correction changed 0 of 12 outputs; the comparison therefore
reports baseline and corrected WER/CER as identical. The detailed internal
stage report is not part of this initial publication.

## Measured runtime

| Quantity | Value |
|---|---|
| Utterances | 12 |
| Audio duration | 124.08 s |
| Total inference time | 272.053 s |
| Mean RTF | 2.276 |
| RTF range | 1.862 – 2.752 |
| Processor load | 0.150 s |
| Model load | 0.391 s |
| Peak RSS | 1,891.3 MB |
| Truncated outputs | 0 |

`RTF` is wall-clock transcription time divided by audio duration, both measured
inside the process without model loading.

## Warnings observed

- SciPy/numpy compatibility warning from importing Transformers
  (`NumPy >=1.23.5,<2.5.0` requested, 2.5.2 detected). SciPy is not used by this
  inference path; the model ran correctly.
- Deprecation warning for custom `forced_decoder_ids`. This is intentional and
  is the verified workaround for this checkpoint.
- "attention mask is not set" warning. Whisper's pad token equals EOS; each
  utterance is processed independently at fixed input length, so this is benign
  for this single-utterance evaluator.
- `max_new_tokens` (440) and `max_length` (448) both set; `max_new_tokens` takes
  precedence, as intended.
- Warnings that custom suppress-logits processors take precedence. These are
  Whisper's own processors; behaviour is unchanged from Stage 2A.
- Unauthenticated Hugging Face Hub warning. No token is configured and the model
  was served from cache.

## Determinism notes

- Decoding is greedy and deterministic in principle; no sampling and no random
  seed are used.
- CPU kernel scheduling and thread count can, in rare cases, change floating
  point results. The recorded config fingerprint, model revision, manifest hash,
  torch version, and thread count make a re-run traceable.
- Prediction records from the interrupted run and the resumed run are
  concatenated in manifest order because the predictor only appends pending
  utterances. The record schema and settings are identical across both parts.
- Do not delete or overwrite `~/.cache/teluguspeech-smoke/`; Stage 2A artifacts
  are preserved and were not touched.

## Frontend toolchain (Stage 10)

| Item | Value |
|---|---|
| Node | 26.13.1 |
| npm | 11.20.0 |
| Vite | 8.3.8 (local, pinned in `frontend/package-lock.json`) |
| Vitest | 4.1.12 |
| TypeScript | 5.9.3 |
| React | 19.3.1 |

Frontend dependencies are installed locally under `frontend/node_modules/` (gitignored)
and pinned via `frontend/package-lock.json`. No Python dependency changed.

## Concurrency, timeouts and cancellation (Stage 11)

- The web service uses a single-concurrency semaphore (`max_concurrent=1`) with a
  5 s queue wait (`QUEUE_WAIT_S`).
- Decode timeout: 30 s (post-decode check; a slow decode cannot be interrupted
  mid-flight because `load_audio` runs in a worker thread and Python threads
  cannot be safely terminated).
- Inference timeout: `min(600, max(30, 6 * duration + 20))` seconds.
- Client disconnects do not free the permit until the worker finishes; in-flight
  inference is not cancellable mid-generation. `peak_rss_mb` in prediction
  records is the process-lifetime maximum RSS, not a per-run delta.
  `generated_tokens` includes decoder prompt tokens.

## Optional translation environment

The translation stack is isolated from the ASR environment and is not required for transcription.

Verified interpreter: CPython 3.13.5 at `$HOME/.venvs/ts-translate/bin/python`, created with `uv venv --python 3.13`. CPU-only PyTorch 2.15.0+cpu was installed from the PyTorch CPU wheel index. Key pinned runtime packages: transformers 4.38.2, tokenizers 0.15.2, IndicTransToolkit 1.1.1, indic-nlp-library-itt 0.1.1, sentencepiece 0.2.3, sacremoses 0.2.0, sacrebleu 2.6.0, numpy 2.5.5, huggingface-hub 0.36.2, safetensors 0.8.0, cython 3.3.2, regex 2026.11.25, tqdm 4.70.1. The full resolved 59-package set was recorded during F3A; `uv pip check` reported all packages compatible.

Representative setup commands (requires network for initial acquisition):

```bash
uv venv --python 3.13 "$HOME/.venvs/ts-translate"
uv pip install --python "$HOME/.venvs/ts-translate/bin/python" \
  --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
uv pip install --python "$HOME/.venvs/ts-translate/bin/python" \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
  transformers==4.38.2 tokenizers==0.15.2 indictranstoolkit==1.1.1 \
  indic-nlp-library-itt==0.1.1 sentencepiece==0.2.3 sacremoses==0.2.0 \
  sacrebleu==2.6.0 numpy==2.5.5 huggingface-hub==0.36.2 safetensors==0.8.0 \
  cython==3.3.2 regex==2026.11.25 tqdm==4.70.1
```

IndicTrans2 checkpoints are acquired into `TELUGUSPEECH_TRANSLATE_MODELS_DIR` (default `$HOME/.cache/teluguspeech-ai/models/indictrans2`) under revision directories `d66a2122ad6d28184f3dc3797b652bd80ae3f65f` and `ffb7582b6d43791f1fb26b2153fc065f2e9ea575`. Only `model.safetensors` plus configuration/tokenizer artifacts are required; duplicate `.bin` weights are excluded. The worker verifies file sizes and SHA-256 against an external acquisition manifest before loading. The manifest is generated by `scripts/acquire_indictrans2.py`, which validates every file against `backend/src/teluguspeech/trusted_artifacts.py` (the historical F3B checksum inventory), not against freshly computed local hashes. Run it with `--models-dir <external path>`; use `--verify-only` for offline verification and `--model indic-en|indic-indic` to restrict the operation. Gated access must be accepted by the owner and standard `hf auth login` used; no credentials are stored in the repository. A fresh online acquisition has not been performed by this project team; only local and mocked verification is recorded.

No model weights, datasets or credentials are stored in the repository.
