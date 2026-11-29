# Evaluation protocol

This document defines what the Stage 2B and Stage 3 numbers mean and what they
do not mean.

## 1. Inference and scoring are separate steps

`predict` receives a **manifest** plus an audio root. The manifest schema has no
reference field, and unknown fields are rejected:

```json
{"utt_id": "...", "audio_path": "audio/....wav", "dataset": "google/fleurs",
 "config": "te_in", "split": "test", "license": "CC-BY-4.0",
 "dataset_revision": "70bb2e...", "duration_s": 8.28,
 "speaker_id": "<speaker-id>", "gender": "<metadata>", "selection_rank": 0,
 "notes": "..."}
```

References live in a separate `*.references.jsonl`:

```json
{"utt_id": "...", "reference": "<raw transcript>"}
```

Guarantees enforced by code and tests:

1. A manifest containing a `reference` key fails validation; it does not get
   silently ignored.
2. `predict` never opens a references file. It has no argument for one.
3. `score` rejects any prediction row containing a key that starts with
   `reference`, because that would indicate supervision leaked into the
   inference artifact.
4. `score` requires an exact one-to-one match between prediction and reference
   `utt_id`s, so missing or extra rows fail loudly.
5. `correct` has no references argument, rejects prediction rows with keys
   starting with `reference`, and validates the source run's config fingerprint,
   manifest SHA-256, exact utterance IDs, model identity, and completed status.
6. `compare` joins the raw and corrected hypotheses against one references file
   on exact utterance IDs. It never feeds references back into prediction or
   correction.

## 2. Text normalization

Normalization is applied only at scoring time. Raw references and hypotheses are
stored unchanged in the metrics output as `reference_original` and
`hypothesis_original`.

Fixed order (see `src/teluguspeech/textnorm.py`):

1. Unicode normalization (`NFC` by default).
2. Remove zero-width characters: U+200B, U+200C, U+200D, U+2060, U+FEFF.
3. Remove all Unicode punctuation (category `P*`), including `।` and commas.
4. Lower-case ASCII letters only. Telugu has no case and is untouched; Latin is
   preserved so English-script output can be measured rather than erased.
5. Collapse whitespace runs to one space and strip the ends.

Explicitly **not** done: digit translation, transliteration, spelling
canonicalisation, removal of Latin letters, or removal of symbols (categories
`S*`).

Stage 3's correction rule is a separate, earlier operation. It collapses
whitespace in the stored transcript but does not remove punctuation, zero-width
characters, case, or word content. Evaluation normalization still runs at
scoring time on both raw and corrected text, so the two layers are not merged.

Consequences: punctuation and spacing differences are not errors, but genuine
spelling or word-choice differences are. `Carpanedo` → `కార్పోనేడో` is one word
substitution in WER even though it is many characters different in CER.

## 3. Metric definitions

- **WER** = `(S + D + I) / N_ref_words`, where words are whitespace tokens of the
  normalized text and `S/D/I` are substitution/deletion/insertion counts from a
  Levenshtein alignment.
- **CER** = `(S + D + I) / N_ref_chars`, where characters are Unicode code points
  of the normalized text **excluding whitespace** by default
  (`cer_keep_spaces=false`).
- **Corpus values are micro-averages**: errors are summed across utterances and
  divided by the summed reference length. Utterances are not averaged, so long
  utterances carry proportionally more weight.
- Per-utterance rates are stored alongside their raw `S/D/I` counts. A rate is
  `null` when that utterance's reference is empty; corpus scoring raises if the
  total reference length is zero.
- `EditCounts` also reports `errors = S + D + I`.

The implementation is in-house and has no runtime metric dependency. The test
suite cross-checks WER and CER against `jiwer 4.0.0` on Telugu examples; `jiwer`
is a development-only dependency.

## 4. Truncation policy

Whisper decoding is capped by `max_new_tokens` (440 in `configs/baseline.json`).
Telugu costs roughly two tokens per character with this tokenizer, so a cap that
is too low silently drops the end of a transcript.

`detect_truncation` strips the decoder-prompt prefix if the Transformers version
includes it, then treats `generated_tokens >= max_new_tokens` as truncation.
Every prediction records `generated_tokens` and `truncated`.

Default policy (`on_truncation="error"`): predictions are still written with the
flag, the run summary is written, and the command exits non-zero. Setting
`on_truncation="mark"` records the flag and exits zero. The Stage 2B run had
**0 truncated outputs out of 12**.

## 5. Split and contamination policy

- Stage 2B performs **no training, tuning, or model selection**. It runs one
  pinned checkpoint on one evaluation slice.
- FLEURS `te_in` **test** is the only split used. It is a reported evaluation
  slice, not a clean independent test set: the model authors list FLEURS test
  among their evaluation data.
- FLEURS `dev` was audited for future work but not used. It shares **130
  speakers** with test (sentences are disjoint). A speaker-independent
  dev/test split therefore cannot be built from FLEURS alone.
- OpenSLR SLR66 is listed by the model authors as evaluation data. It is not
  independent or uncontaminated and was not used.
- The 12-utterance subset is a systematic archive-order sample, not random. Four
  of its utterances were used in the Stage 2A smoke test.
- Do not tune on this subset and then report it as test data. A future tuning
  stage needs a separately defined development slice and a held-out evaluation
  slice that is not reused for decisions.
- Do not combine splits in one score file. Run and score each manifest
  separately; the corpus metrics are only meaningful within a single defined
  slice.

## 6. Code-switching policy

Code-switched results must be reported separately from Telugu-only results. The
12-utterance subset is **not** a code-switch evaluation set:

- One reference contains an English-script entity (`Carpanedo`); the model
  emitted `కార్పోనేడో` (transliterated).
- One unrelated hypothesis contains Latin `Iraq`, while its reference sentence
  uses `ఇరాక్`.
- There is no matched pair demonstrating English-script retention.

Therefore this stage makes **no claim** about code-switch robustness, English
retention, or mixed-script accuracy. That requires genuine conversational
code-switched audio, which is currently unavailable (IndicVoices blocked, CoSTA
and Swecha excluded).

## 7. Run identity and artifacts

Each run directory contains:

- `predictions.jsonl` — one record per utterance, written incrementally.
- `run_meta.json` — config fingerprint, full run config, manifest path and
  SHA-256, status, and, when present, model/load/torch metadata. The Stage 2B
  `run_meta.json` lacks the `model` block because an earlier no-op resume
  rewrote it; that run's model identity is consistently recorded in every
  prediction row, and Stage 3 records that provenance source explicitly.
- `run_summary.json` — counts, truncation list, audio/inference totals, peak RSS.
- `metrics.json` — corpus and per-utterance WER/CER with originals and normalized
  text.

Stage 3 derived artifacts live in a separate directory:

- `predictions_corrected.jsonl` — raw `hypothesis`, derived
  `corrected_hypothesis`, and per-row correction version/fingerprint/changed/edits.
- `predictions_corrected.meta.json` or a chosen `--meta` path — source and output
  hashes, manifest/run metadata provenance, model identity, changed IDs, and rule
  frequencies.
- `metrics_compare.json` — corpus and per-utterance baseline/corrected WER/CER,
  signed deltas, status counts, rule frequencies, and validation results.

A prediction run can be resumed only when the config fingerprint and manifest
SHA-256 match the original run exactly. This prevents mixing outputs from
different manifests or settings. Correction is a separate command and does not
alter raw prediction or resume behavior.

## 8. Known limitations

- Small, non-random subset; wide per-utterance variance.
- Read speech only; no spontaneous conversation.
- Speaker overlap between FLEURS dev and test.
- Model-card evaluation overlap for FLEURS test and SLR66.
- WER is sensitive to word segmentation and transliteration; CER is the more
  stable signal on this data, but neither is a benchmark.
- CPU-only, greedy decoding, no external language model. Stage 3 adds only a
  deterministic whitespace-formatting correction layer; there is no lexical or
  code-switch correction.

## 9. Stage 3 correction protocol

The correction layer is post-prediction and formatting-only. It does not call a
model or a remote service and has no references input. Its only rule is
`collapse_whitespace`: runs of Unicode whitespace become one ASCII space, with
leading/trailing whitespace stripped. No non-whitespace character is changed.
If the text is already canonical, the original transcript is returned unchanged.

The corrected prediction artifact keeps `hypothesis` exactly as written by ASR
and adds `corrected_hypothesis` and a `correction` object:

```json
{"version": "stage3-format-v1", "fingerprint": "<sha256>",
 "changed": false, "edits": []}
```

The sidecar records source/output hashes, manifest and run metadata hashes,
model identity, correction version/fingerprint, changed utterance IDs, and rule
frequency. `correct` refuses truncated rows, reference fields, duplicates,
missing/extra IDs, schema mismatches, inconsistent config/model identity, and
unmatched manifest hashes. It refuses to write over its source and will not
replace an existing output unless `--overwrite` is passed.

## 10. Baseline-versus-corrected comparison

`compare` scores both stored hypotheses against the same references using the
same normalization and requires exact utterance-ID matching. It reports corpus
and per-utterance baseline/corrected WER/CER, edit counts, signed deltas,
percentage-point deltas, rule frequencies, and validation arrays.

Delta orientation is explicit:

```text
delta = corrected - baseline
negative delta = fewer errors = better
positive delta = more errors = worse
```

Per-utterance status is `improved` when WER falls and CER does not rise, or WER
is unchanged and CER falls; `regressed` is the symmetric case; `mixed` means one
metric improves while the other worsens; `unchanged` means neither moves by more
than `1e-12`. A zero delta is not labeled an improvement.

The Stage 3 whitespace-only correction on the 12-utterance subset changed 0 of
12 outputs and produced a zero WER/CER delta. That is an identity result, not
evidence that correction improves ASR. The detailed internal stage report is
not part of this initial publication.
