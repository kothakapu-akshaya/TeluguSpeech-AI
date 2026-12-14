# TeluguSpeech-AI

**Repository:** https://github.com/kothakapu-akshaya/TeluguSpeech-AI

TeluguSpeech-AI is an offline-first local speech and translation application. It transcribes Telugu audio with a pinned pretrained Whisper checkpoint, preserves the raw and formatting-normalized transcripts separately, and can translate the selected transcript into 21 enabled user-facing target-script entries using locally hosted IndicTrans2 checkpoints. The React 19 frontend and Starlette backend run on localhost; after initial setup and artifact acquisition, inference does not use external APIs.

## Problem and objectives

Telugu speech recognition output needs careful review: raw ASR hypotheses, whitespace-normalized copies and user edits must remain distinguishable. The project provides:

- Local Telugu speech-to-text with immutable original transcript preservation.
- Formatting-only normalization with explicit user feedback.
- Editable transcript views with copy and download.
- Local multilingual translation from Telugu with explicit, user-initiated requests.
- Independent interface, typing and translation language preferences.
- A canonical language registry that advertises only capabilities that are actually implemented and available.

Intended use cases are local transcription review, controlled translation experiments, and research demonstrations. This is not a hosted service, a real-time streaming product, or a general-purpose multilingual ASR system.

## Features

Implemented:

- Telugu speech-to-text using a pinned pretrained Whisper model on CPU.
- Upload validation: 15 MiB audio-file limit with bounded multipart overhead, 300 s duration limit, container and content checks, FFmpeg/FFprobe-based probing where available.
- Long-audio segmentation into contiguous ≤30 s chunks with segment-count reporting and no silent discard.
- Original transcript (raw ASR hypothesis), formatting-normalized transcript, user edits keyed by view, and translated transcript held as separate state.
- Normalization feedback: "No formatting changes were needed." or a formatting-normalization notice. User-visible normalization collapses whitespace only (`" ".join(text.split())`); punctuation, zero-width characters, letter case and Unicode form are preserved. It does not correct spelling, grammar or meaning. Evaluation scoring uses a separate normalization documented in [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md).
- Transcript editing, original/normalized view switching, reset edits, copy and download of the selected view.
- Local IndicTrans2 translation with explicit Translate button, AbortController cancellation, stale-response protection, translated view, and copy/download of translated text.
- 17 unique interface locales with 86 canonical localization keys; RTL support for Urdu and Arabic-script Kashmiri.
- Light, dark and system theme handling; independent persisted preferences for interface language and theme.

Not implemented: neural phonetic typing, candidate suggestion component, transliteration API, external inference services, reliable Telugu-English code-switching, or a noise-removal model. An opt-in code-switching hybrid was implemented and evaluated but **rejected** on the development protocol; Whisper Telugu remains the default ([results](docs/code_switching.md)).

## Technology stack

| Layer | Technology |
|---|---|
| Frontend | React 19, Vite, TypeScript, Vitest, Testing Library |
| Backend | Python 3.11+, Starlette, Uvicorn, python-multipart |
| ASR | Transformers, PyTorch CPU, pinned `vasista22/whisper-telugu-small` |
| Audio | soundfile, FFmpeg/FFprobe for non-soundfile containers |
| Translation | Separate CPU PyTorch environment, safetensors, pinned IndicTrans2 checkpoints, isolated JSON-over-stdio worker |
| Testing | pytest, Vitest, Ruff |
| Localization | Canonical 81-key English schema plus per-locale TypeScript dictionaries |

Verified runtime versions and translation environment requirements are recorded in [`docs/reproducibility.md`](docs/reproducibility.md).

## Architecture

```mermaid
flowchart TD
    UI["React 19 frontend"] --> API["Starlette backend"]
    UI --> REG["Canonical language registry"]
    API --> UP["Upload validation: 15 MB / 300 s / content checks"]
    UP --> FF["FFmpeg / FFprobe metadata probe"]
    UP --> PRE["Audio preprocessing: 16 kHz resampling"]
    PRE --> ASR["Whisper ASR (CPU, pinned checkpoint)"]
    ASR --> SEG["Long-audio segmentation (up to 30 s chunks)"]
    SEG --> OUT["Original transcript + formatting-normalized transcript"]
    OUT --> STATE["Editable transcript state (per-view edits)"]
    STATE --> UI
    API --> GATE["Shared inference resource gate"]
    GATE --> TW["Isolated IndicTrans2 worker (one checkpoint resident)"]
    TW --> MODELS["Local pinned safetensors checkpoints"]
    REG --> GATE
    GATE --> UI
```

The translation worker is optional: missing translation dependencies or model artifacts never disable ASR.

## Application workflow

1. Upload a supported audio file.
2. Start transcription and observe the loading state.
3. Review original and formatting-normalized transcript views and the normalization feedback.
4. Edit the selected transcript; edits are preserved per view and never overwrite the original.
5. Select a translation target explicitly.
6. Press **Translate** — translation is never triggered by typing or by changing the target.
7. Review the translated output; if the source changes afterwards, the translation is marked stale.
8. Copy or download the selected transcript or the translated output.

Interface language selection is independent of transcript language and translation target. Changing it does not reset transcripts or trigger inference.

## Language support

| Capability | Supported scope |
|---|---|
| ASR input | Telugu only (`tel_Telu` decoding), pinned Whisper checkpoint |
| Translation source | Telugu only |
| Translation targets | 21 user-facing target-script entries across 20 distinct languages, including English |
| Telugu identity | `te → te` is an explicit identity operation, not model-generated translation |
| Interface locales | 17 unique enabled locales, 86 canonical keys |
| Direct typing | Native-script Unicode editing through the existing textarea |
| Neural phonetic typing | Deferred; unavailable |

Manipuri — Meitei Mayek (`mni-mtei`) and Santali — Ol Chiki (`sat`) are
excluded from user-facing selectors. Manipuri — Bengali (`mni-beng`) remains
available for direct native-script typing. These removals do not change the
canonical backend registry or underlying IndicTrans2 model capabilities.

### Enabled translation target-script entries

| ID | Language | IndicTrans2 tag | Script | Direction |
|---|---|---|---|---|
| as | Assamese | asm_Beng | Bengali | ltr |
| bn | Bengali | ben_Beng | Bengali | ltr |
| brx | Bodo | brx_Deva | Devanagari | ltr |
| doi | Dogri | doi_Deva | Devanagari | ltr |
| en | English | eng_Latn | Latin | ltr |
| gu | Gujarati | guj_Gujr | Gujarati | ltr |
| hi | Hindi | hin_Deva | Devanagari | ltr |
| kn | Kannada | kan_Knda | Kannada | ltr |
| ks-arab | Kashmiri (Arabic) | kas_Arab | Arabic | rtl |
| kok | Konkani | gom_Deva | Devanagari | ltr |
| mai | Maithili | mai_Deva | Devanagari | ltr |
| ml | Malayalam | mal_Mlym | Malayalam | ltr |
| mr | Marathi | mar_Deva | Devanagari | ltr |
| ne | Nepali | npi_Deva | Devanagari | ltr |
| or | Odia | ory_Orya | Odia | ltr |
| pa | Punjabi | pan_Guru | Gurmukhi | ltr |
| sa | Sanskrit | san_Deva | Devanagari | ltr |
| sd-arab | Sindhi (Arabic) | snd_Arab | Arabic | rtl |
| sd-deva | Sindhi (Devanagari) | snd_Deva | Devanagari | ltr |
| ta | Tamil | tam_Taml | Tamil | ltr |
| ur | Urdu | urd_Arab | Arabic | rtl |

Telugu-to-Telugu is available separately as an identity operation.

### Enabled interface locales

| ID | Language | BCP 47 | Script | Direction |
|---|---|---|---|---|
| en | English | en | Latin | ltr |
| te | Telugu | te-IN | Telugu | ltr |
| hi | Hindi | hi-IN | Devanagari | ltr |
| as | Assamese | as-IN | Bengali | ltr |
| bn | Bengali | bn-IN | Bengali | ltr |
| doi | Dogri | doi-IN | Devanagari | ltr |
| gu | Gujarati | gu-IN | Gujarati | ltr |
| kn | Kannada | kn-IN | Kannada | ltr |
| ks-arab | Kashmiri (Arabic) | ks-Arab-IN | Arabic | rtl |
| mai | Maithili | mai-IN | Devanagari | ltr |
| ml | Malayalam | ml-IN | Malayalam | ltr |
| ne | Nepali | ne-IN | Devanagari | ltr |
| pa | Punjabi | pa-IN | Gurmukhi | ltr |
| sa | Sanskrit | sa-IN | Devanagari | ltr |
| sd-deva | Sindhi (Devanagari) | sd-Deva-IN | Devanagari | ltr |
| ta | Tamil | ta-IN | Tamil | ltr |
| ur | Urdu | ur-IN | Arabic | rtl |

Unavailable interface locales: Bodo, Kashmiri (Devanagari), Konkani, Manipuri (Bengali and Meitei Mayek), Marathi, Odia, Santali (no Ol Chiki font in the tested environment) and Sindhi (Arabic). Most new dictionaries are machine-translated and **provisional**, not native-speaker reviewed.

## System requirements

Tested environment (not a guaranteed minimum): Debian Linux, CPU-only execution, Python 3.13.5, Node.js with npm, FFmpeg/FFprobe on `PATH`, 16 GB RAM, 16 GB swap partition, ~9 GB RAM available during typical validation. Validation was performed on localhost only; GPU support and cross-platform compatibility are not claimed.

Translation adds a separate Python environment and local model cache. Storage planning should allow several GiB for the ASR and translation model artifacts.

## Installation and setup

Initial setup requires internet access to acquire packages and models; inference afterwards is local.

1. Create the ASR environment and install dependencies:

   ```bash
   python3 -m venv --system-site-packages "$HOME/.venvs/teluguspeech-ai"
   "$HOME/.venvs/teluguspeech-ai/bin/python" -m pip install -r backend/requirements-dev.txt
   ```

   Runtime web dependencies are listed in `backend/pyproject.toml` under the `web` extra and in `backend/requirements.txt`.

2. Install frontend dependencies and build:

   ```bash
   cd frontend
   npm install
   npm run build
   ```

3. Acquire the pinned ASR model using the identifier and revision in `backend/configs/baseline.json` (`vasista22/whisper-telugu-small`, revision `717212f9c4c16a78a86ddcb98f93c7f73ef8a5cc`) into the local Hugging Face cache. See [`docs/reproducibility.md`](docs/reproducibility.md).

4. Optional translation setup: create a separate environment with the CPU-only PyTorch index and install the pinned packages documented in [`docs/reproducibility.md`](docs/reproducibility.md). The owner must accept access to both gated IndicTrans2 repositories and authenticate with `hf auth login`; credentials are never stored in this repository.
   Acquire artifacts and generate the required manifest with the portable utility:

   ```bash
   python scripts/acquire_indictrans2.py --models-dir "$HOME/.cache/teluguspeech-ai/models/indictrans2"
   python scripts/acquire_indictrans2.py --models-dir "$HOME/.cache/teluguspeech-ai/models/indictrans2" --verify-only
   ```

   `--model indic-en|indic-indic` limits the operation to one checkpoint. The utility downloads only the approved safetensors, configs and reviewed custom files, verifies them against a shared trusted artifact inventory (sizes and SHA-256 for every file, including custom Python), preserves authoritative LFS SHA-256 for weights, and atomically writes `acquisition_manifest.json`. It never executes model code. Artifacts remain outside the repository; inference works offline after setup.

Translation paths and limits are configurable through `TELUGUSPEECH_TRANSLATE_*` environment variables; frontend serving can be adjusted with `TELUGUSPEECH_FRONTEND` and `TELUGUSPEECH_FRONTEND_DIST`.

## Running the application

```bash
cd backend
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` for the React build or `/classic` for the classic template. Development mode: `cd frontend && npm run dev`. Stop the server with `Ctrl+C`. This configuration is intended for localhost use, not internet-facing deployment.

## API

All endpoints are localhost-only in the validated configuration.

- `GET /health` — ASR/translation readiness, model and worker state; no model loading.
- `GET /api/formats` — supported audio formats and FFmpeg availability.
- `GET /api/languages` — registry metadata, capability states, runtime translation availability.
- `POST /transcribe` and `POST /api/transcribe` — multipart form field `audio`; returns `transcript`, `normalized_transcript`, duration/timing fields, segment count and `request_id`.
- `POST /api/translate` — JSON `{"text":"…","source_language":"te","target_language":"hi"}`; returns `translation`, identifiers, `model_id`, `inference_s`, `segment_count`, `request_id`.

Limits: 15 MiB audio file, bounded request-body overhead, 300 s audio duration, 64 KiB translation body, 8,000-character translation text, 256-token model limit, one in-flight translation queued with bounded timeouts. Typed error envelopes include `error_code`, `message` and usually `request_id`; the middleware-level 413 response for oversized uploads contains `error_code` and `message` but no request identifier.

## AI/ML models

The production ASR model is a pretrained Telugu Whisper checkpoint; TeluguSpeech-AI did not train it. The experimental LoRA adapter is not enabled in production. Translation uses pretrained IndicTrans2 distilled checkpoints (`d66a2122…` for Indic→English and `ffb7582b…` for Indic→Indic), loaded from local safetensors in an isolated worker. No external inference API is required after setup.

## Research and evaluation

The production configuration is the experimentally selected baseline: the pinned Telugu Whisper
checkpoint, CPU float32 greedy inference, fixed contiguous ≤30 s segmentation, the existing
translation path and no experimental enhancement enabled. Evaluation methodology and its limits are
recorded in [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md); scoring uses micro-averaged
WER/CER with the documented normalization.

**Independent Telugu short-form evaluation (Whisper baseline).** Development split (15 recordings):
WER 28.6957 %, CER 17.5749 %. Observed held-out split (45 recordings): WER 31.6239 %, CER
18.4595 %. These are reproduced from retained predictions; the held-out split has been observed and
is not a fresh sealed test set. Results are not speaker-independent and are not a population claim.

**Noise sensitivity (exploratory pilot).** 24 public FLEURS `te_in` recordings (23 speakers),
96 transcriptions on a separate Colab GPU, paired clean and additive white Gaussian noise conditions:

| Condition | WER | CER |
|---|---:|---:|
| N0 clean | 39.8664 % | 12.8851 % |
| N15 dB | 43.2071 % | 17.5224 % |
| N10 dB | 51.0022 % | 21.7622 % |
| N5 dB | 57.0156 % | 29.6125 % |

Degradation is monotonic across the tested conditions. This is exploratory evidence of baseline
sensitivity in a separate GPU environment; it does **not** demonstrate improved noise robustness,
natural-noise robustness, production latency, or population-level behaviour.

**Experiments that did not improve production:**

- **Transcript correction** — conservative formatting/repeated-span safety is retained; lexical
  correction was rejected (zero lexical gain, worse WER/CER for non-zero configurations).
- **Bilingual restoration** — no qualifying configuration; the production path remains a no-op.
- **Hybrid code-switching recognition** — implemented and evaluated as a documented negative result;
  the automatic hybrid is rejected and Whisper Telugu remains the default.
- **Adaptive segmentation** — inconclusive and not integrated; fixed 30 s segmentation is retained.
  Long recordings beyond a 30 s chunk are transcribed as contiguous segments, but very long or
  edge-case recordings retain the documented truncation risk.
- **Translation quality** — translation is functionally validated only. No BLEU/chrF++, human
  adequacy ratings or native linguistic certification exist; script presence is not quality.

Earlier research also covered SLR66 and FLEURS audits, controlled decoding comparisons, a LoRA pilot
that did not meet its predefined improvement threshold, and deferred phonetic-typing experiments.
No state-of-the-art, speaker-independent, fresh-final-set, adapted-segmentation or code-switching
accuracy claim is made.

## Performance and resources

F9 sampled observations: ASR process RSS ≈ 1.84 GiB, translation worker RSS ≈ 1.70 GiB, combined ≈ 3.54 GiB with ~7 GiB RAM available; these are sampled, not peak-instrumented values. CPU inference is functional but not real-time; long audio takes proportionally longer. Translation warm latency for short sentences was roughly 1–2 s in earlier API validation; neural phonetic candidates were far slower and remain deferred.

## Testing and validation

```bash
cd backend && python -m pytest -q
cd frontend && npm test -- --run
ruff check backend/src backend/tests
cd frontend && npm run typecheck && npm run build
```

Verified implementation state (2026-12-14 final validation): **531** tracked backend tests passed,
**93** frontend tests passed in 11 files, tracked-code Ruff clean, strict TypeScript clean, and the
production Vite build succeeded. The private WP3/WP4 research-notebook test modules (kept outside the
published repository) are excluded from the release count because they require optional research
dependencies. No CI workflows exist;
these are local runs, not CI evidence. Automated backend/frontend component tests, backend Ruff,
strict TypeScript and the production build are the validation gates. Independent accuracy
evaluations exist for the baseline and are summarised above. Manual browser acceptance was recorded
by the owner at **20 of 22 checks**; the two remaining checks (distinct original/normalized views and
stale-translation marking after an edit) were accepted through implementation inspection and
automated tests rather than a live interactive pass. Native IME live composition remains unverified.

## Project structure

```text
backend/        Starlette app, ASR service, translation worker, language registry, tests
frontend/src/   React app, components, hooks, locale dictionaries, tests
data/manifests/ Local-only evaluation manifests and references; excluded from GitHub
docs/           Implementation, research, validation and quality-gate documentation
experiments/    Frozen research summaries
notebooks/      Sanitized Colab notebooks
scripts/        Data preparation scripts
```

Generated caches, virtual environments, `node_modules`, build output and external model artifacts are excluded from the published source structure.

## Privacy, security and limitations

Inference is local; audio is uploaded to the local server and temporary files are removed. Limits bound uploads, duration and translation bodies. FFmpeg/FFprobe use argv lists, translation uses `create_subprocess_exec` with sanitized environments, and the worker verifies pinned artifacts against a historical trusted inventory. This is not OS-level network isolation. `npm audit` and OSV API queries have been performed; advisory details and unresolved owner risk acceptance are recorded in [`docs/security.md`](docs/security.md). No claim of vulnerability-free dependencies is made.

Frozen evaluation manifests and their reference files are retained in owner-managed local storage and excluded from publication pending redistribution review. They can be regenerated with the scripts in `scripts/` using owner-acquired datasets.

Limitations: limited Telugu-English code-switching accuracy — the automatic hybrid was evaluated as a documented negative result and is not enabled — no dedicated denoising model, whitespace normalization is not semantic correction, CPU latency, machine localization quality not independently certified, unavailable locales/script variants, deferred phonetic typing, observed rather than fresh held-out ASR evaluation, unvalidated translation quality, exploratory-only noise sensitivity, and unverified live interactive browser/IME behavior (manual acceptance 20/22; two checks accepted via source inspection and automated tests; native IME live composition unverified).

## Future work

Potential future directions (not implemented): a fresh sealed evaluation set, automated interactive browser end-to-end checks, UI/responsive/RTL polish, expanded native-reviewed localization, safe font provisioning for Ol Chiki, and a separately approved phonetic-typing compatibility experiment.

## Documentation

- [Evaluation protocol](docs/evaluation_protocol.md) — metrics, normalization and interpretation limits
- [Research ASR backends](docs/asr_backends.md) — opt-in Whisper and CTC backends, artifact verification and timing boundaries
- [Independent evaluation dataset preparation](docs/independent_evaluation_dataset.md) — private metadata, manifest/reference generation, validation and freezing
- [Reproducibility](docs/reproducibility.md) — environment, commands and artifact hashes
- [Security notes](docs/security.md) — dependency advisories and mitigations
- [Troubleshooting](docs/troubleshooting.md) — setup and runtime diagnostics
- [Model and dataset attribution](docs/model_and_dataset_attribution.md) — upstream licenses and redistribution notes
- [Bilingual transcript restoration](docs/bilingual_restoration.md) — opt-in, research-only native-to-Latin loanword restoration and its safety gates
- [Code-switching hybrid recognition](docs/code_switching.md) — opt-in script-aware reconciliation: design, evaluated negative result, corrected baseline and limitations

Internal implementation plans, progress logs, research decisions, individual stage reports and proposals are intentionally excluded from this initial publication; essential methodology, results, limitations and security disclosures are retained in the documents above and in this README.

## Licensing and attribution

The repository includes an MIT `LICENSE` file for the project source. Upstream models, datasets and libraries retain their own licenses: IndicTrans2 and IndicXlit are MIT; Aksharantar is CC-BY for manually collected data and CC0 for mined/existing sources; third-party Python and JavaScript packages retain their declared licenses. Model and dataset redistribution terms require separate review; do not assume open-source code licenses permit redistribution of weights or datasets. See [`docs/model_and_dataset_attribution.md`](docs/model_and_dataset_attribution.md).

The initial publication repository is https://github.com/kothakapu-akshaya/TeluguSpeech-AI. No badges, CI status, download counts or contributor list are included in this initial publication.
