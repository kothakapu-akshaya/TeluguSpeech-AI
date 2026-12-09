# Conservative transcript correction (research)

This document describes the experimental correction layers introduced for the
conservative Telugu transcript-correction work. The **production default remains
formatting-only correction** (`collapse_whitespace`): no lexical substitution,
no repeated-span removal and no model inference is enabled by default.

## 1. Layer model

| Layer | Name | Input | Role |
|---|---|---|---|
| C0 | Raw ASR | model output | baseline; never mutated |
| C1 | Formatting-only | C0 | existing production control (`correction.correct_text`) |
| C2 | Repeated-span removal | C0 | bounded exact-run collapse; research only |
| C3 | Lexical correction | C0 | high-confidence OOV substitution from a private frequency vocabulary |
| C4 | Combined | C0 | C2 then C3; tested only after C2 and C3 have independent evidence |

Every layer writes a separate `corrected_hypothesis`. The raw hypothesis is
preserved verbatim, and each applied rule records its rule name, parameters,
span/position, original text, replacement text and score where applicable.
Correction receives predictions, manifest metadata and run metadata only; it
never receives references. Scoring is a separate operation.

## 2. C2 — repeated-span removal

Exact repetition is not proof of a decoding loop. The detector therefore
requires long consecutive exact runs and applies a strict removal budget:

- single words must repeat at least **4** times; **2** copies are kept;
- 2–5-grams must repeat at least **3** times; **1** copy is kept;
- cumulative removals may not exceed **40%** of the utterance tokens;
- the final content token is never removed, and no empty output is produced.

Every removal is audited. If development predictions do not exhibit at least
two qualifying loops, C2 remains a synthetic-tested experiment and is not
integrated. The detector is implemented in
`backend/src/teluguspeech/correction_repetition.py`; measurement is available
through `scripts/measure_loop_prevalence.py`.

## 3. C3 — corpus-driven lexical correction

### Vocabulary and licensing

The frequency vocabulary is built **only** from the authorized SLR66 train
split. SLR66 is licensed **CC BY-SA 4.0** (Google, 2018–2019). The derived
frequency artifact is treated as private, research-only material: it is not
committed to Git and must not be redistributed or published without a separate
licensing decision. The build script never writes source transcripts; it writes
only aggregate counts and the frequency table.

The known literal trailing `\n` artifact in some SLR66 references is stripped
before vocabulary normalization; it is a source artifact, not lexical content.

`scripts/build_slr66_vocabulary.py` accepts an explicitly supplied training
references file and records its SHA-256, split label, utterance count, token
counts and vocabulary fingerprint in the artifact metadata. It does not read
audio, development predictions, held-out references or the final evaluation
set.

### Eligibility and abstention

Only OOV tokens that are:

- entirely Telugu script (no Latin, digits or punctuation),
- at least three code points long, and
- not a negation particle or one edit from one

are considered. Tokens already present in the frequency vocabulary are left
unchanged. Latin text, numerals, punctuation and short tokens are hard-skipped.

Candidates are vocabulary entries within a length-dependent code-point edit
distance (1 for length 3–4, 2 for length 5–8, 3 for length ≥ 9). A simple,
explainable score combines edit distance, log frequency and length similarity.
A candidate is accepted only when it beats the runner-up by a configurable
margin, clears the minimum score, is not protected, and stays within the
per-utterance cap (at most two corrections or 5% of tokens, whichever is
smaller). Ties and near-ties abstain.

There is **no validated named-entity detector**. Proper names are protected
only by conservative abstention, ambiguity and length gates, and manual audit;
dictionary absence does not prove that a word is wrong.

### Evaluation and acceptance

Development evaluation reports C0–C4 WER/CER, changed-utterance rate,
corrections per utterance, overcorrection rate on reference-correct tokens,
mean/p95 latency and process peak RSS. The lexical layer is accepted only with:

- at least 1.00 absolute percentage-point WER improvement,
- no material CER regression (> +0.50 pp),
- overcorrection ≤ 0.5% of reference-correct tokens,
- no meaning-changing edits in the manual audit,
- p95 latency < 50 ms per short utterance,
- incremental peak memory < 200 MiB.

A layer that fails is excluded from the integrated pipeline and reported as a
negative result. It is not silently omitted.

## 4. Safety probes

`backend/tests/fixtures/correction_safety_probes.json` is a synthetic,
non-sensitive probe set covering negation, numerals, names, Latin/acronyms,
repeated emphasis, short tokens, punctuation and code-mixed sentences. Every
probe has an expected decision. Any edit on a preserve probe is a reviewed
failure, not a tuned outcome.

## 5. Commands

```bash
# Build a private vocabulary from authorized training text (external output).
PYTHONPATH=backend/src python scripts/build_slr66_vocabulary.py \
    --references /path/to/slr66_train.references.jsonl \
    --out /path/to/private/slr66_train_vocab.json

# Measure repeated-span prevalence in authorized predictions (text only).
PYTHONPATH=backend/src python scripts/measure_loop_prevalence.py \
    --predictions /path/to/dev/predictions.jsonl \
    --out /path/to/loop_prevalence.json

# Compare C0-C4 on authorized development predictions and references.
PYTHONPATH=backend/src python scripts/evaluate_transcript_correction.py \
    --predictions /path/to/dev/predictions.jsonl \
    --references /path/to/dev/references.jsonl \
    --vocabulary /path/to/private/slr66_train_vocab.json \
    --out /path/to/correction_dev_evaluation.json \
    --tune
```

Prediction, reference and vocabulary artifacts are private and stay outside
Git. The scripts do not load a model or access the held-out/final evaluation
set.
