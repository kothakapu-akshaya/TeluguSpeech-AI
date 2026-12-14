# Research ASR backends

The application's default and production ASR path remains the pinned Telugu
Whisper checkpoint loaded by `teluguspeech.inference.BaselineASR`. The
evaluation CLI also supports **explicitly configured, opt-in research
backends** for controlled model comparison. Research backend selection never
changes the production configuration or web application behaviour.

## Supported families

| Family key | Architecture | Typical use |
|---|---|---|
| `whisper` | `WhisperForConditionalGeneration` | Telugu-fine-tuned and multilingual Whisper checkpoints |
| `wav2vec2_ctc` | `Wav2Vec2ForCTC` | Character-level CTC acoustic models |

A backend is selected by the `backend` block in a run configuration. Selection
is never inferred from the model name, and unsupported family keys are
rejected. There is no plugin discovery, dynamic import or
`trust_remote_code` loading.

## Configuration

A legacy configuration has three sections (`model`, `inference`,
`normalization`) and no `backend` block. Its canonical JSON and SHA-256
fingerprint are unchanged by the research API. When `backend` is absent it is
omitted entirely from canonical serialization, so historical baseline
fingerprints remain reproducible.

A research configuration adds a fourth, explicit section:

```json
{
  "model": {
    "model_id": "owner/model",
    "revision": "0123456789abcdef0123456789abcdef01234567",
    "device": "cpu",
    "dtype": "float32",
    "local_files_only": true
  },
  "inference": {
    "language": "te",
    "task": "transcribe",
    "num_beams": 1,
    "max_new_tokens": 440,
    "use_cache": true,
    "target_sample_rate": 16000,
    "on_truncation": "error"
  },
  "normalization": {
    "unicode_form": "NFC",
    "remove_zero_width": true,
    "lowercase_latin": true,
    "strip_punctuation": true,
    "collapse_whitespace": true,
    "cer_keep_spaces": false
  },
  "backend": {
    "family": "whisper",
    "artifact": {
      "filename": "model.safetensors",
      "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
      "size": 123456789,
      "format": "safetensors"
    },
    "settings": {
      "decoding": "greedy",
      "prompt_style": "language_task"
    }
  }
}
```

Rules enforced by `teluguspeech.config`:

- `family` must be `whisper` or `wav2vec2_ctc`.
- `artifact` is required for every research backend.
- `format` is `safetensors` or `pytorch`. CTC research backends require
  `safetensors`. A `pytorch` artifact is accepted only for a Whisper checkpoint
  whose pinned revision has no safetensors weight; it requires an explicit
  `size` and is trusted only through the exact size and SHA-256 check. There is
  no automatic format fallback.
- `sha256` must be 64 lowercase hexadecimal characters; `size` is optional but
  is verified when present.
- Unknown keys in `backend`, `backend.artifact` and `backend.settings` are
  rejected.
- Architecture-specific settings are validated per family. Whisper accepts
  `decoding` and `prompt_style`; CTC accepts `decoding`, `blank_token_id`,
  `word_delimiter` and `on_unmapped`. A field belonging to the other family is
  rejected instead of being silently ignored.
- Adding or changing any backend field changes the configuration fingerprint,
  so different research configurations cannot share a run identity.

### Whisper settings

- `decoding`: `greedy` (the only supported value).
- `prompt_style`:
  - `forced_ids` uses the processor's decoder prompt ids, matching the legacy
    Telugu checkpoint mechanism.
  - `language_task` passes `language` and `task` to `generate`, which is
    appropriate for newer multilingual checkpoints that publish language/task
    mappings.

The effective mechanism and the resolved decoder ids are recorded in run
metadata and prediction diagnostics.

### CTC settings

- `blank_token_id`: the CTC blank class. Prefer an explicit value; otherwise
  the model's declared `pad_token_id` is used. Do not assume every CTC model
  uses the same blank id.
- `word_delimiter`: the tokenizer character that represents a word boundary
  (commonly `|`). It is rendered as a space after decoding.
- `on_unmapped`: `error` (default) raises when the model predicts a class id
  outside the tokenizer vocabulary; `unk` explicitly substitutes the tokenizer's
  unknown token instead.

There is no beam search, language model or external decoder.

## Artifact verification and offline loading

Before any research weight is loaded, the backend:

1. Resolves the repository snapshot for the configured `model_id` and pinned
   `revision` inside the local Hugging Face cache.
2. Compares the configured weight filename, size and SHA-256 with an
   independently recorded pin in `teluguspeech.asr.trusted_identities`. A
   weight file with no reviewed pin is rejected before any cache path is read.
   This means a caller cannot make an arbitrary pickle or safetensors file
   acceptable by supplying a hash that matches it.
3. Resolves the configured weight file and accepts the normal cache symlink
   layout, including the hub-level `blobs/<prefix>/<hash>` store used by
   Xet-backed caches. Symlinks that escape the trusted cache blob roots are
   rejected.
4. Verifies the file size and SHA-256 against the configuration.
5. Validates the safetensors header structure when the artifact format is
   `safetensors`: JSON shape, dtype, non-negative dimensions and data offsets
   bounded by the file's data section. This is a structural check, not
   authentication of tensor bytes.
6. Rejects a snapshot that contains a competing weight file (for example both
   `model.safetensors` and `pytorch_model.bin`, or a sharded index), because the
   loader could otherwise select a different file.
7. Loads the model from the **verified snapshot directory** with
   `local_files_only=True`, so the file that was checked is the file the loader
   selects.

A missing file, size mismatch, checksum mismatch, unrecognized revision,
invalid header, unsafe symlink or unpinned weight aborts loading. There is no
fallback to an unverified file. Adding a new research checkpoint requires a
reviewed code change to the pinned identity table; there is no runtime
registration or download path.

## Thread settings

Environment variables such as `OMP_NUM_THREADS` are requests, not proof.
Research metadata records the effective intra-op and inter-op counts read back
from torch (`torch_intra_op_threads`, `torch_inter_op_threads`). A controlled
run that requires fixed threads must call
`teluguspeech.asr.threading.require_thread_settings` and fail closed when the
effective values differ from the frozen protocol.


## Diagnostics and prediction records

Research predictions retain the existing identity and scoring fields. They add:

- `asr_family`
- `decoder`
- `timing_method`
- `artifact` (filename, SHA-256, size)
- `backend_diagnostics`
- `status` (`ok` or `empty`)

Whisper diagnostics include `generated_tokens`, `max_new_tokens`, `truncated`,
the effective prompt style and resolved decoder ids. CTC diagnostics include
`frame_count`, `blank_token_id`, collapsed/decoded token counts, output classes,
unmapped ids and an `empty` flag.

CTC frame counts are never written as `generated_tokens`, and Whisper-specific
truncation fields are not fabricated for CTC. For CTC predictions the
Whisper-only `language`, `task`, `num_beams`, `max_new_tokens` and `use_cache`
fields are `null`.

The scorer remains architecture-neutral: it consumes `utt_id` and `hypothesis`
and never inspects backend diagnostics. Reference isolation is unchanged —
prediction has no references argument, and the manifest schema still rejects
reference fields.

## Input-window policy

Whisper has a 30-second architectural input window. The evaluation CLI rejects
longer audio before loading the model. Wav2Vec2 CTC has no equivalent fixed
window, so its backend reports `input_window_s = None`; long-audio chunking
remains a separate application policy rather than an evaluation default.

## Timing methodology

Two labelled boundaries exist:

- `legacy.v1-excludes-decode`: the historical baseline timer, which stops
  before final text decoding. It is preserved for existing runs and is the
  default production path.
- `e2e.v1-includes-decode`: the research timer, which covers feature
  extraction, the forward pass or generation, and decoding to text.

`timing_method` is recorded in run metadata and every research prediction.
End-to-end values must not be compared directly with historical timings
without accounting for this difference. Model initialization is measured
separately (`processor_load_s`, `model_load_s`).

## Running a research prediction

Research backends use the existing CLI:

```bash
teluguspeech predict \
  --config path/to/research-config.json \
  --manifest path/to/manifest.jsonl \
  --data-root path/to/audio \
  --out path/to/output
```

Acquire and verify the model artifacts separately. Research backends always
load locally, and `--allow-download` is rejected when a `backend` block is
present, so acquisition cannot happen implicitly during prediction. Resume
checks reject a changed model, revision, backend, artifact or manifest
identity.

## Opt-in adapter application

A verified PEFT/LoRA adapter can be applied to the research Whisper backend
without changing the production path. Set `TELUGUSPEECH_WHISPER_ADAPTER` to an
adapter directory containing `adapter_manifest.json` and
`adapter_model.safetensors`. The manifest must record the pinned base model and
revision plus the weights SHA-256; both are verified before PEFT is imported or
weights are loaded. If verification fails, loading stops with an explicit
error.

When the variable is unset, no adapter code imports PEFT and no adapter is
loaded. Roll back by unsetting the variable and restarting the process. The
adapter path, mode and verified base pin appear in backend metadata and
diagnostics; the production application does not read this variable.

The adapter path is experimental research infrastructure. No adapter was
validated for this project, no production configuration enables one, and the
evaluated code-switching experiment does not depend on it.

## Scope

This interface supports controlled research evaluation. It does not change the
production model, does not add training or fine-tuning, does not modify
tokenizers, and does not implement transcript correction. Model accuracy and
runtime must be measured; loading and decoding successfully is not evidence of
recognition quality.
