# Code-switching hybrid recognition

This document describes an **opt-in, research-only** path for Telugu–English
mixed-script recognition. The production default remains the pinned Whisper
Telugu model with no hybrid escalation. No model is downloaded, loaded or run
unless a caller explicitly builds the hybrid backend.

## 1. Scope and status

- The enhancement is a **script-aware reconciliation layer**, not a new ASR
  architecture and not a trained model.
- Implementation and synthetic unit tests are complete.
- Model-level evaluation is **not** complete and **not** started. No WER, CER,
  English-token precision/recall or latency claim is made by this document.
- Two licence-clear bilingual candidates are verified (§2). Evaluation is
  prepared and awaits owner approval to download weights and run inference.

Implementation: `backend/src/teluguspeech/asr/hybrid.py`.
Tests: `backend/tests/test_asr_hybrid.py` (no model loading).
`HybridBackend` is constructed directly by a research runner; it is not a
config-selectable registry family.

## 2. Candidate verification (metadata only, 2026-12-13)

| Candidate | Licence | Access | Role / assessment |
|---|---|---|---|
| `vasista22/whisper-telugu-small` | Apache-2.0 | Public; cached locally | Primary Telugu model. Telugu-finetuned; often renders spoken English in Telugu script. |
| `prasadvittaldev/svanita-0.6b` | CC-BY-4.0 | Public, ungated | **Preferred bilingual candidate.** FastConformer + TDT, ~622M, `ParakeetForTDT`. Emits Telugu in native script and code-switched English in Latin script. Claims faster-than-real-time CPU decoding. Requires `transformers>=5.12.1`; the local stack (5.5.0) has no `ParakeetForTDT`, so it is not loadable locally. |
| `balasriharsha/dragonfly` | MIT | Public, ungated | **Alternative bilingual candidate.** Whisper-large-v3-turbo fine-tune, 809M, `WhisperForConditionalGeneration` — loadable by the existing `whisper` backend family with no new code. Emits Latin-script English plus punctuation. Also ships a whisper.cpp GGML file. |
| `openai/whisper-small` | Apache-2.0 | Public; weights not cached | Previously rejected as a Telugu-only model (dev WER 204.35%); superseded by the two candidates above. |
| `ai4bharat/indic-conformer-600m-multilingual` | MIT | Gated | No verified Latin-English code-switch output; custom runtime. Not usable without access approval. |
| `ai4bharat/indic-seamless` | CC-BY-NC-4.0 | Gated | Rejected: non-commercial licence. |
| `viswamaicoe/swecha-gonthuka-asr` | Unresolved | Public; cached | Telugu CTC; not bilingual; licence unresolved. |
| `viswamaicoe/vachik-spanda-telugu-callcentre-5M` | CC-BY-4.0 | Public; cached | Text-to-speech model; rejected. |

**Conclusion:** two licence-clear, ungated Telugu–English candidates now exist.
Neither is verified by this project on its own audio; their published WER is
vendor-reported and is not treated as evidence here. Weights are not downloaded
or distributed by this repository.

## 3. Enhancement design

`HybridBackend` wraps a primary backend and a lazily built secondary backend:

1. The primary backend transcribes an utterance.
2. An escalation policy decides whether the secondary model runs:
   - `never` (default): primary only;
   - `on_zero_latin`: run the secondary only when the primary output contains
     Telugu tokens but no Latin tokens (a code-mixed utterance rendered entirely
     in Telugu script);
   - `always`: run both views (evaluation only).
3. The secondary backend is constructed at most once, on first escalation.
4. `reconcile_hypotheses` selects a whole hypothesis. It never splices tokens.

The secondary is accepted only when all hold:

- it adds at least `min_english_gain` Latin-script tokens (default 1);
- it is non-empty and contains no Unicode replacement character;
- it is not a decoding loop: its most frequent token covers at most
  `max_dominant_token_ratio` of its tokens (default 0.5, checked from 4 tokens);
- it is not a length explosion: at most `max_length_ratio` times the primary's
  token count (default 2.0);
- it loses no Telugu tokens beyond one per gained Latin token: each gained Latin
  word may replace one Telugu-script loanword, and `max_telugu_token_loss`
  (default 0.0) tolerates only further loss;
- it keeps at least `min_secondary_telugu_ratio` Telugu characters among
  Telugu+Latin characters (default 0.5);
- it retains at least `min_telugu_char_retention` of the primary's Telugu
  character count (default 0.75).

Otherwise the primary hypothesis is returned unchanged. Every decision records
a reason in `diagnostics["hybrid"]`.

### 3.1 Hallucination and regression guards

The guards exist because a "more English" hypothesis is not automatically a
better transcript. Each targets a concrete failure mode:

| Failure mode | Guard | Rejection reason |
|---|---|---|
| Whisper/Paraformer decoding loops on short clips | dominant-token share | `secondary_repetition_loop` |
| Secondary appends unrelated trailing text | length ratio vs primary | `secondary_too_long` |
| Secondary collapses to Latin-only or near-empty Telugu | Telugu character ratio | `secondary_script_collapse`, `telugu_script_lost` |
| Secondary keeps token count but truncates Telugu words | Telugu character retention | `telugu_char_loss` |
| Secondary is broken text | replacement-character rejection | `secondary_replacement_chars` |

`min_telugu_char_retention` is deliberately 0.75 rather than 1.0: replacing a
native-script loanword with a Latin word legitimately removes Telugu
characters, and a stricter value would block the enhancement's purpose. The
guard only catches severe truncation, not expected substitution.

For the same reason the Telugu-token rule allows **one** lost Telugu token per
gained Latin token. A naive "never lose a Telugu token" rule was tested and
rejected: it forbade exactly the intended fix, because a primary transcript
`నేను ఆఫీస్ కి ...` has more Telugu tokens than the correct mixed-script output
`నేను office కి ...`. Only loss beyond the gained-Latin allowance counts as
unjustified.

### 3.2 Inference cost

`on_zero_latin` is a coverage-first policy, and its cost must be stated plainly:
a genuinely Telugu-only utterance produces no Latin tokens, so the policy
escalates on **essentially every Telugu-only utterance**. That set is also the
set the ≤0.5 pp Telugu-only regression gate protects, so the Telugu-preservation
guards carry the entire safety burden there.

`HybridBackend` therefore records `utterances`, `escalations` and
`escalation_rate` in `metadata()["hybrid"]["counters"]`. Evaluation must report
the escalation rate alongside RTF; an escalation rate near 1.0 with RTF above
the 1.5× envelope is a negative result for the policy, not a reason to relax
the gate.

## 4. Evaluation design (prepared, not executed)

One Colab run compares three conditions on **identical inputs**:

| Condition | Model(s) | Purpose |
|---|---|---|
| **C0** | Model A only (`vasista22/whisper-telugu-small`) | Reference point; production behaviour |
| **C1** | Svanita (or Dragonfly) only | Does a bilingual model alone solve it? |
| **C2** | Model A first, bilingual second, `reconcile_hypotheses` decides | Does routing add anything over the best single model? |

Svanita is the primary bilingual candidate and Dragonfly the fallback, because
Svanita is the cheaper CPU decoder; Dragonfly is run only if Svanita is
unavailable or fails to load. CPU and GPU runs are measured separately: one
device per run, results tagged with the device, and never compared across it.

### 4.1 No genuine mixed-script reference set exists for Telugu–English

A metadata-only survey on 2026-12-13 found no public, licence-clear, audio-backed
dataset with genuine Latin-script English inside Telugu reference transcripts:

| Source | Audio | Genuine Latin English in reference | Verdict |
|---|---|---|---|
| IndicVoices `telugu` | yes | no — English written in Telugu script | unsuitable |
| Kathbath, indicvoices_r | yes | no — native script | unsuitable |
| `eswardivi/Telugu_ASR_corpus` | yes | no — e.g. `సెప్టెంబర్`, `బ్యాంకు` | unsuitable |
| `anishka/CodeSwitching-TE-EN` | no — CoNLL-U text only | yes | no audio |
| `zenyn/Code-Switching-Test` | yes | no transcripts (preference labels) | unsuitable |

Consequently the **code-mixed WER gate and the English-token gate are reported
as `NOT_EVALUATED`**, not as a pass and not as a failure. A Telugu-script
reference must never be substituted for a mixed-script one.

What remains measurable, and is what the run measures: Telugu-only WER/CER
regression on FLEURS `te_in`, RTF against the 1.5× gate, peak RSS, escalation
rate, other-script leakage, empty hypotheses and determinism.

### 4.2 Measurement limits on the code-mixed slice

If a genuine mixed-script source is later authorized, the code-mixed slice is
scored as:

1. WER and CER against the unmodified reference, using the repository's existing
   scoring conventions unchanged.
2. English-token precision/recall over Latin tokens in the reference, with
   `n_english_ref_tokens` reported.
3. Latin-token rate per condition, as a descriptive diagnostic only.

The slice is accepted only if `verify_cs_reference_source` confirms genuine
mixed-script references (at least 40 utterances containing Latin tokens and at
least 30 reference Latin tokens). Otherwise the stage fails closed and both
data-dependent gates stay `NOT_EVALUATED`.

## 5. Evaluation gates (provisional)

Before any held-out run, freeze the configuration and thresholds.

- English-token precision ≥ 90% and recall ≥ 25% — or `NOT_EVALUATED` when no
  genuine mixed-script reference exists;
- code-mixed WER improves by ≥ 1.0 pp absolute over C0 — or `NOT_EVALUATED` for
  the same reason;
- Telugu-only WER and CER regress by ≤ 0.5 pp absolute;
- no script collapse, other-script leakage or truncation increase;
- real-time factor ≤ 1.5× C0, measured per device, with the escalation rate
  reported alongside it and peak RSS recorded;
- deterministic outputs and passing focused tests.

A negative result is reported as a negative result. Thresholds are not adjusted
after seeing results, and `NOT_EVALUATED` is never reported as a pass.

## 6. How to evaluate (authorized runs only)

```python
from teluguspeech.asr import HybridBackend, build_backend_for_config

primary = build_backend_for_config(primary_config)
hybrid = HybridBackend(
    primary,
    lambda: build_backend_for_config(secondary_config),
    policy="on_zero_latin",
)
try:
    result = hybrid.transcribe(samples, sample_rate)
finally:
    hybrid.close()
```

Use matched inputs and the existing scoring conventions. Do not upload private
evaluation audio, references or predictions to cloud environments. Do not
change production defaults.

## 7. Limitations

- Whole-hypothesis selection is conservative; it cannot recover an English word
  that the secondary model omits.
- `on_zero_latin` cannot detect code-mixing when the primary emits at least one
  Latin token, and it escalates on nearly all Telugu-only audio (§3.2).
- No language identification model is used.
- The layer is unvalidated on real mixed speech.
- Published WER figures for both candidate models are vendor-reported and are
  not independent evidence.
- No public audio-backed Telugu–English mixed-script reference set is available,
  so code-mixed WER and English-token precision/recall cannot currently be
  measured at all (§4.1).
