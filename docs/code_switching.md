# Code-switching hybrid recognition

This document describes an **opt-in, research-only** path for Telugu–English
mixed-script recognition. The production default remains the pinned Whisper
Telugu model with no hybrid escalation. No model is downloaded, loaded or run
unless a caller explicitly builds the hybrid backend.

## 1. Scope and status

- The enhancement is a **script-aware reconciliation layer**, not a new ASR
  architecture and not a trained model.
- Implementation and synthetic unit tests are complete.
- Model-level evaluation is **not** complete. No WER, CER, English-token
  precision/recall or latency claim is made by this document.
- Evaluation is blocked on owner approval for a secondary model and for
  authorized development-data inference.

Implementation: `backend/src/teluguspeech/asr/hybrid.py`.
Tests: `backend/tests/test_asr_hybrid.py` (no model loading).
`HybridBackend` is constructed directly by a research runner; it is not a
config-selectable registry family.

## 2. Candidate verification (metadata only, 2026-12-13)

| Candidate | Licence | Access | Role / assessment |
|---|---|---|---|
| `vasista22/whisper-telugu-small` | Apache-2.0 | Public; cached locally | Primary Telugu model. Telugu-finetuned; often renders spoken English in Telugu script. |
| `openai/whisper-small` | Apache-2.0 | Public; weights not cached locally | Possible secondary English-capable candidate. Previously rejected as a Telugu-only model (dev WER 204.35%); only viable as a secondary view. Requires owner-approved download. |
| `ai4bharat/indic-conformer-600m-multilingual` | MIT | Gated; authentication required | Indic multilingual ASR. No verified Latin-English code-switch output; custom ONNX runtime; not usable without access approval and extra integration. |
| `ai4bharat/indic-seamless` | CC-BY-NC-4.0 | Gated | Rejected for integration: non-commercial licence. |
| `viswamaicoe/swecha-gonthuka-asr` | Unresolved | Public; cached locally | Telugu CTC model; not a bilingual candidate; licence/provenance still unresolved. |
| `viswamaicoe/vachik-spanda-telugu-callcentre-5M` | CC-BY-4.0 | Public; cached locally | Text-to-speech model, not ASR; rejected for this task. |

**Conclusion:** no verified, locally available, licence-clear Telugu–English
bilingual ASR model is currently available. Model-level comparison must wait
for explicit approval.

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
- it does not lose more than `max_telugu_token_loss` of the primary's pure
  Telugu tokens (default 0.0);
- it keeps at least `min_secondary_telugu_ratio` Telugu characters among
  Telugu+Latin characters (default 0.5);
- it is non-empty and contains no Unicode replacement character.

Otherwise the primary hypothesis is returned unchanged. Every decision records
a reason in `diagnostics["hybrid"]`.

## 4. Evaluation gates (provisional)

Before any held-out run, freeze the configuration and thresholds. On an
authorized code-mixed development set:

- English-token precision ≥ 90% and recall ≥ 25%;
- code-mixed WER improves by ≥ 1.0 pp absolute over the primary baseline;
- Telugu-only WER and CER regress by ≤ 0.5 pp absolute;
- no script collapse or truncation increase;
- real-time factor ≤ 1.5× the primary baseline and peak memory within the
  agreed envelope;
- deterministic outputs and passing focused tests.

A negative result is reported as a negative result. Thresholds are not adjusted
after seeing results.

## 5. How to evaluate (authorized runs only)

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

## 6. Limitations

- Whole-hypothesis selection is conservative; it cannot recover an English word
  that the secondary model omits.
- `on_zero_latin` cannot detect code-mixing when the primary emits at least one
  Latin token; `always` costs a second inference pass.
- No language identification model is used.
- The layer is unvalidated on real mixed speech until the evaluation gate is
  approved and executed.
