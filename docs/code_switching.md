# Code-switching hybrid recognition

This document describes an **opt-in, research-only** path for Telugu–English
mixed-script recognition. The production default remains the pinned Whisper
Telugu model with no hybrid escalation. A development evaluation completed on
2026-12-14 produced a **negative overall result**: the automatic reconciliation
hybrid did not pass the frozen protocol and is **not** integrated. No production
default, model pin or decoding parameter changed.

## 1. Scope and status

- The enhancement is a **script-aware reconciliation layer**, not a new ASR
  architecture and not a trained model.
- Implementation and synthetic unit tests are complete.
- The development evaluation is **complete** and reported as a negative result
  (§6). It used a GPU session on development data only. The held-out slice was
  never authorized or run.
- The evaluation is **exploratory**: the code-mixed development slice contains
  20 utterances, below the 30-utterance adequacy mark. No claim of general
  code-switching capability is made.
- Only aggregate metrics are reported here. Row-level predictions, per-utterance
  hypotheses and the evaluation audio are not published.
- The hybrid and adapter remain disabled research infrastructure. Neither can
  change default application behaviour (§2).

Implementation: `backend/src/teluguspeech/asr/hybrid.py`.
Tests: `backend/tests/test_asr_hybrid.py` (synthetic fixtures, no model loading).
`HybridBackend` is constructed directly by a research runner; it is not a
config-selectable registry family and the application never imports it.

## 2. Why this cannot affect the default application

| Control | Behaviour |
|---|---|
| Registry families | `SUPPORTED_FAMILIES = ("whisper", "wav2vec2_ctc")`; configuration validation rejects any other family, including `hybrid`. |
| Construction | `HybridBackend` is only built explicitly by a research runner. The web application loads `teluguspeech.inference.BaselineASR` and never references the hybrid module. |
| Escalation default | `policy="never"` runs the primary backend only. `always` and `on_zero_latin` are evaluation-only. |
| Secondary model | Built lazily, at most once, and only on an actual escalation. It is never constructed under `policy="never"`. |
| Adapter | Applied only inside the research Whisper backend when `TELUGUSPEECH_WHISPER_ADAPTER` is explicitly set. The production application does not read that variable; unsetting it and restarting restores the default path. |
| Model pin | `vasista22/whisper-telugu-small` @ `717212f9…`, CPU float32 greedy decoding, `max_new_tokens=440` — unchanged. |

## 3. Candidate verification (metadata only, 2026-12-13)

| Candidate | Licence | Access | Role / assessment |
|---|---|---|---|
| `vasista22/whisper-telugu-small` | Apache-2.0 | Public; cached locally | Primary Telugu model. Telugu-finetuned; often renders spoken English in Telugu script. |
| `prasadvittaldev/svanita-0.6b` | CC-BY-4.0 | Public, ungated | **Bilingual candidate used as C1 in the development run.** FastConformer + TDT, ~622M, `ParakeetForTDT`. Emits Telugu in native script and code-switched English in Latin script. Requires `transformers>=5.12.1`, which was installed inside the evaluation session only; it is not a project dependency. |
| `balasriharsha/dragonfly` | MIT | Public, ungated | **Fallback candidate, not run.** Whisper-large-v3-turbo fine-tune, 809M — loadable by the existing `whisper` family with no new code. |
| `openai/whisper-small` | Apache-2.0 | Public; weights not cached | Previously rejected as a Telugu-only model (dev WER 204.35%); superseded. |
| `ai4bharat/indic-conformer-600m-multilingual` | MIT | Gated | No verified Latin-English code-switch output; custom runtime. |
| `ai4bharat/indic-seamless` | CC-BY-NC-4.0 | Gated | Rejected: non-commercial licence. |
| `viswamaicoe/swecha-gonthuka-asr` | Unresolved | Public; cached | Telugu CTC; not bilingual; licence unresolved. |
| `viswamaicoe/vachik-spanda-telugu-callcentre-5M` | CC-BY-4.0 | Public; cached | Text-to-speech model; rejected. |

Neither bilingual candidate is distributed or pinned by this repository. Their
published WER figures are vendor-reported and are not treated as evidence here.

## 4. Enhancement design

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

### 4.1 Hallucination and regression guards

The guards exist because a "more English" hypothesis is not automatically a
better transcript. Each targets a concrete failure mode:

| Failure mode | Guard | Rejection reason |
|---|---|---|
| Decoding loops on short clips | dominant-token share | `secondary_repetition_loop` |
| Secondary appends unrelated trailing text | length ratio vs primary | `secondary_too_long` |
| Secondary collapses to Latin-only or near-empty Telugu | Telugu character ratio | `secondary_script_collapse`, `telugu_script_lost` |
| Secondary keeps token count but truncates Telugu words | Telugu character retention | `telugu_char_loss` |
| Secondary is broken text | replacement-character rejection | `secondary_replacement_chars` |

The retention value is deliberately 0.75 rather than 1.0: replacing a
native-script loanword with a Latin word legitimately removes Telugu characters,
and a stricter value would block the enhancement's purpose. The guard only
catches severe truncation, not expected substitution. For the same reason the
Telugu-token rule allows one lost Telugu token per gained Latin token.

### 4.2 Inference cost

`on_zero_latin` is a coverage-first policy, and its cost must be stated plainly:
a genuinely Telugu-only utterance produces no Latin tokens, so the policy
escalates on **essentially every Telugu-only utterance**. That set is also the
set the ≤0.5 pp Telugu-only regression gate protects, so the Telugu-preservation
guards carry the entire safety burden there.

`HybridBackend` records `utterances`, `escalations` and `escalation_rate` in
`metadata()["hybrid"]["counters"]`. Escalation rate must be reported alongside
RTF; an escalation rate near 1.0 with RTF above the 1.5× envelope is a negative
result for the policy, not a reason to relax the gate.

## 5. Evaluation design (executed 2026-12-14)

One GPU run compared three conditions on identical inputs, with the thresholds
frozen before the run:

| Condition | Model(s) | Purpose |
|---|---|---|
| **C0** | Model A only (`vasista22/whisper-telugu-small`) | Reference point; production behaviour |
| **C1** | Svanita only | Does a bilingual model alone solve it? |
| **C2** | Model A first, Svanita second, `reconcile_hypotheses` decides | Does routing add anything over the best single model? |

Two development slices were used:

- **Telugu-only regression slice**: the first 150 records of the FLEURS `te_in`
  test split. This is public data and its content fingerprint is recorded in
  the run summary.
- **Code-mixed development slice**: 20 owner-collected Telugu–English
  mixed-script utterances (134 reference word tokens, 53 Latin-script reference
  tokens), used for development only and not publicly released. Its consent is
  owner-attested, not independently verified.

CPU and GPU runs are measured separately and never pooled. Only the GPU run was
executed; **CPU efficiency is unverified** and the GPU RTF is not transferable
to CPU.

### 5.1 Frozen gates

- English-token precision ≥ 90% and recall ≥ 25%;
- code-mixed WER improves by ≥ 1.0 pp absolute over C0;
- Telugu-only WER and CER regress by ≤ 0.5 pp absolute;
- no script collapse, other-script leakage or truncation increase;
- real-time factor ≤ 1.5× C0, per device, with escalation rate and peak RSS
  reported;
- deterministic outputs and passing focused tests.

A negative result is reported as a negative result. Thresholds were not adjusted
after seeing results, and `NOT_EVALUATED` is never reported as a pass.

## 6. Results (GPU, development data only)

### 6.1 Aggregate metrics

Percentages are WER / CER. Telugu slice `n=150`; code-mixed development slice
`n=20`.

| Condition | Telugu WER / CER | Code-mixed WER / CER | English P / R (code-mixed) |
|---|---:|---:|---:|
| C0 (Whisper Telugu) | 26.20 / 8.69 *(reported)* | 51.49 / 52.86 | — / 0.00 |
| C1 (Svanita) | 38.36 / 14.99 | 32.09 / 28.21 | 82.76 / 45.28 |
| C2 (reconciliation) | 28.84 / 10.77 | 50.00 / 51.21 | 100.00 / 3.77 |

Only the C0 Telugu row can be independently recomputed from retained
row-level evidence; see §6.2 and §6.3. C1 and C2 figures are the **reported
aggregate summary only**.

### 6.2 Gate outcomes

| Gate | Result | Value |
|---|---|---|
| English-token precision / recall | **FAIL** | C2 code-mixed precision 100% but recall 3.77% < 25% |
| Code-mixed WER gain | PASS | +1.4925 pp over C0 |
| Telugu-only WER regression | **FAIL** | +2.6357 pp > 0.5 pp |
| Telugu-only CER regression | **FAIL** | +2.0745 pp > 0.5 pp |
| RTF vs C0 | PASS | 1.0292× |
| Determinism / escalation rate | Not recorded | Cannot be verified |

**Overall: FAIL.** The automatic hybrid is rejected for production. The
code-mixed WER "gain" is exactly **2 word errors out of 134** reference word
tokens: C2 is almost identical to C0 and added only two English tokens. A gain
of that size on 20 utterances is not a practical code-switching improvement.

Svanita alone (C1) shows descriptive code-mixed promise — lower code-mixed WER
and substantially more correct English tokens — but its Telugu WER is about 12
percentage points worse than C0, its English precision is below the 90% gate,
and its leak rate is non-zero. It did **not** pass the frozen protocol and is
**not** a validated production replacement.

### 6.3 C0 Telugu recomputation and the duplicate-ID defect

The first 150 FLEURS `te_in` test records contain **16 repeated sentence ids**
(134 unique ids) with identical references but different audio lengths. The
evaluation checkpoints were keyed by `utt_id`, so resume duplicated the later
row at both positions and dropped the earlier one. Consequences of that defect:

| Item | Reported summary | Full 150-row checkpoint |
|---|---:|---:|
| WER | 26.20% | **26.44%** |
| CER | 8.69% | **8.90%** |
| Audio duration | 1669.68 s | 1663.38 s |

The duplicate rows are valid audio, not corruption: all 150 rows match the
public FLEURS records row for row. The loader now matches checkpoint rows to
their slice position by `(utt_id, reference)` in file order, so all 150 rows are
restored exactly. Report the recomputed values as the correct C0 baseline; the
Telugu regression gate fails either way (+2.64 pp reported, +2.40 pp using the
recomputed baseline, against a 0.5 pp limit).

### 6.4 Evidence retained and not retained

- Retained privately: the final aggregate summary, the completed C0 Telugu
  checkpoint (150 rows) and a checkpoint archive.
- **Not retained: final C1 and C2 checkpoints**, and the code-mixed C0
  checkpoint contains only a header. Their row-level outputs therefore cannot
  be recomputed or released, and their metrics remain reported aggregates.
- Peak memory in the summary (4790.4 MB RSS / 2425.9 MB GPU) is identical for
  all six condition blocks because it reads process-lifetime maxima. It is a
  cumulative run peak, not a per-condition measurement. C2 inference seconds
  are the C0+C1 sum, not an independently measured end-to-end time.

## 7. Interpretation and decision

- **Whisper `vasista22/whisper-telugu-small` remains the production default.**
- **Automatic hybrid reconciliation is rejected for production.** It fails the
  English-token and Telugu-regression gates.
- The hybrid implementation is preserved as **disabled research
  infrastructure** for reproducibility. It cannot affect defaults (§2).
- **Svanita is not integrated** into the production application and is not a
  validated replacement. A future explicit bilingual mode would be a separate,
  separately validated task.
- **No further LoRA training or threshold tuning** is pursued for this
  objective.
- The development results are exploratory. No held-out evaluation exists, so no
  generalization claim is made.
- CPU efficiency remains unverified.

## 8. How to evaluate (authorized runs only)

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

## 9. Limitations

Technical:

- Whole-hypothesis selection is conservative; it cannot recover an English word
  that the secondary model omits.
- `on_zero_latin` cannot detect code-mixing when the primary emits at least one
  Latin token, and it escalates on nearly all Telugu-only audio (§4.2).
- No language identification model is used.
- C1/C2 row-level outputs and final checkpoints are unavailable, so those
  metrics are not independently reproducible.
- CPU efficiency, battery cost and through-device latency are unmeasured.
- Determinism was not recorded in the completed run.

Evaluation evidence:

1. Consent is **not independently verified**.
2. **No signed participant records exist**.
3. Speaker separation is **owner-attested**.
4. Recordings are **not authorized for public release**.
5. The evaluation is **preliminary and exploratory**.

Published WER figures for the candidate models are vendor-reported and are not
independent evidence. The code-mixed development slice is small, and its
references were manually reviewed but not independently audited.
