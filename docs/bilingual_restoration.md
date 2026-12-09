# Bilingual transcript restoration

This document describes an opt-in, research-only component that restores a
small closed vocabulary of English loanwords from Telugu-script ASR output to
Latin script. It is **not** a code-switch ASR model, a transliteration system, a
translation layer or a production default. The production correction pipeline
and all existing defaults are unchanged.

The implementation lives in
`backend/src/teluguspeech/correction_bilingual.py`. It operates on text only and
never loads a model or reads audio.

## 1. Purpose and scope

Telugu ASR often emits an English loanword in Telugu script (for example, a
native-script spelling of "laptop") even when the reference transcript uses the
Latin spelling. The restoration layer proposes a Latin replacement only when:

- the native token has an entry in a licensed transliteration index, and
- the highest-scoring candidate is unambiguous enough under a conservative
  margin, minimum-score and per-utterance budget.

The component is intentionally narrow. It does not attempt open-vocabulary
code-switching, named-entity recognition or unrestricted transliteration.

## 2. Licensing and attribution

The restoration index is built from two authorized sources only:

- **Aksharantar Telugu data** — upstream rows are licensed **CC-BY-4.0** for
  manually created pairs and **CC0-1.0** for mined/existing pairs. Attribution
  is required for CC-BY portions.
- **SCOWL / `wamerican` English wordlist** — the installed package copyright
  (`/usr/share/doc/wamerican/copyright`) documents the SCOWL permissive license
  and the Kevin Atkinson/SCOWL permission notice.

The builder does **not** infer or verify a license or split. It requires the
caller to supply `--source-label`, `--split-label`,
`--aksharantar-license-label` and `--english-license-label` attestations and
records them verbatim. The metadata marks these labels as caller-supplied and
records `aksharantar_sha256`, `english_wordlist_sha256` and the index and
provenance fingerprints. Do not claim a particular split unless the caller has
attested it.

The derived index is a private research artifact. It is not committed to Git
and is not redistributed. The build script refuses to write an index inside the
repository.

Development predictions and references are never used to build vocabulary or
the index. The protected Telugu frequency artifact, when supplied, is used only
as an optional context safeguard; it never supplies English candidates.

## 3. Building the index

`scripts/build_bilingual_index.py` streams the Aksharantar JSONL and the English
wordlist rather than loading either file into memory. It normalizes native and
candidate tokens, discards candidates that are not present in the supplied
English vocabulary, counts pairs, and retains at most `--candidate-depth`
candidates per native token (highest frequency, then lexical order). The
protocol cap is 5; depth 5 is accepted and depth 6 is rejected. Although rows
are streamed, the builder retains the distinct native/candidate pair counts and
candidate lists needed to choose the final entries, so peak memory grows with
the number of distinct pairs rather than with the raw file size.

```bash
PYTHONPATH=backend/src python scripts/build_bilingual_index.py \
    --aksharantar /path/to/tel_train.json \
    --english-wordlist /usr/share/dict/american-english \
    --out /path/to/private/bilingual_index.json \
    --source-label "Aksharantar Telugu" \
    --split-label "train" \
    --aksharantar-license-label "CC-BY-4.0 manual / CC0-1.0 mined" \
    --english-license-label "SCOWL/wamerican permissive (verified package copyright)" \
    --candidate-depth 5
```

The output is JSON containing `schema_version`, index and provenance
fingerprints, source hashes, caller-supplied labels, aggregate counts and the
entries. Existing output is not overwritten unless `--overwrite` is supplied,
and output paths inside the repository are refused.

## 4. Token eligibility

A native token is considered only when it is:

- entirely Telugu letters and combining marks after NFC normalization,
  zero-width removal and punctuation removal,
- at least one letter and at least three code points long, and
- not carrying internal punctuation, mixed-script material, Telugu-script
  numerals or other non-letter characters.

Latin tokens, numerals, punctuation-only tokens and short tokens are hard-skipped
and never replaced. The raw transcript is retained verbatim in
`RestorationResult.raw_text`; the restored text is a separate value.

English-token detection for evaluation and duplicate protection is ASCII-only:
a standalone token counts as English only when its punctuation-stripped core is
entirely ASCII letters. Latin substrings inside mixed-script tokens are not
counted or used as duplicate evidence.

## 5. Scoring and abstention

For each indexed native token, candidates are ranked by:

```
score = weight_match * match_strength
      + weight_frequency * log1p(frequency)
      + weight_length * length_similarity
```

Because the index is a transliteration lexicon, `match_strength` is **1.0 for
every retained pair**. It is not an acoustic, phonetic or semantic similarity
estimate. `length_similarity` is the code-point length ratio in `[0, 1]`.

A replacement is applied only when all of the following hold:

- the token is eligible and not protected;
- the candidate is within the configured candidate depth (`1` to `5`);
- the top score is at least `min_score`;
- the top score exceeds the runner-up by at least `margin` (a single candidate
  has no runner-up and is decided by `min_score` and protection);
- the per-utterance replacement cap has not been reached;
- the candidate is not already present as a standalone Latin token in the raw
  transcript (case-insensitive), which prevents duplicate restoration.

Ambiguous scores, low scores, missing candidates and protected tokens abstain.
Duplicate suppression increments a dedicated abstention counter. Whitespace and
punctuation are preserved exactly; only the eligible core of a replaced token
changes. The result records every edit with its rule, position, raw token,
candidate, score, margin, frequency and candidate count.

## 6. Safety safeguards

- **Explicit protection.** `protected_tokens` always abstain.
- **Training-frequency protection.** When an authorized Telugu frequency map is
  supplied, a token at or above `context_min_telugu_frequency` abstains.
- **Per-utterance budget.** At most `max_replacements` edits are applied.
- **Duplicate guard.** A candidate already present in the raw Latin text is not
  inserted again.
- **Raw preservation.** The original text is never mutated.
- **Determinism.** Index, configuration and result fingerprints are stable for
  the same inputs.

There is no validated named-entity detector. Proper names are protected only by
index coverage, explicit protection, frequency protection, conservative
abstention and manual audit. Absence of a candidate is not evidence that a word
is wrong.

The public safety-probe fixture is synthetic. It includes unprotected negative
probes where a tempting candidate exists but the matcher must abstain through
the margin, frequency protection or duplicate guard, so safety is not asserted
only by explicit protection. The private probe file used for real evaluation is
not part of the repository.

## 7. Evaluation protocol

`scripts/evaluate_bilingual_restoration.py` is a text-only evaluation CLI. It
joins predictions and references by `utt_id` and requires an exact ID match. It
scores raw and restored hypotheses with the existing metrics
(`teluguspeech.metrics.score_pair` and `aggregate_scores`) under the standard
`NormalizationConfig`.

Restoration decisions are scored as follows:

- **Expected English instances** are case-insensitive standalone ASCII-letter
  tokens in the reference.
- **Restored true positives** are restoration decisions that align to the
  matching expected English token at the aligned position.
- **Preserved English instances** are expected English instances that were
  already correct as Latin in the raw hypothesis. They are not restoration
  decisions and are not penalised as false negatives.
- **False positives** are conservative: unmapped alignments, insertions, a
  non-English reference alignment, a different English word, a stale edit, or
  an edit applied where the raw hypothesis was already correct.
- **False negatives** are expected English instances that are neither restored
  true positives nor already-correct preserved instances, including ASR
  omissions.
- **Protocol recall** is `(restored_true_positives + preserved_english_instances)
  / expected_english_instances`. It is undefined only when there are no expected
  English instances.
- **Restoration recall** is `restored_true_positives / (restored_true_positives +
  false_negatives)`; it is `None` when there are no restoration targets.
- **Precision** is `restored_true_positives / (restored_true_positives +
  false_positives)`.
- **Telugu-only false substitutions** count false positives that align to a
  non-English reference token or to an insertion.
- **Unmapped decisions** count edits whose position or reference alignment
  cannot be mapped. Alignment is the deterministic token-level Levenshtein
  alignment; this is not a measured count of multiple optimal alignment paths.

Type-level counts are computed from per-utterance type sets. Aggregation uses
global set unions, not sums of per-utterance type counts, so a repeated type is
counted once. Type precision uses the union of restored and false types.

The evaluation also reports precision, both recall definitions, type-level
variants, English preservation before and after, WER/CER raw versus restored
(signed and absolute percentage-point deltas), WER on Telugu-only utterances,
changed utterances, corrections, wall and CPU latency (mean, median, p95,
maximum) and whole-process peak RSS. Index and configuration fingerprints are
cached, so latency measurement does not recompute whole-index hashes.

`--tune` runs a small pre-registered grid of 16 configurations: margins
`0.5, 1.0, 1.5, 2.0` × maximum replacements `1, 3` × frequency-protection
thresholds `0, 2`. A configuration qualifies only with zero observed
Telugu-only false substitutions, precision at least `0.90`, protocol recall at
least `0.25`, no material WER regression, and no material Telugu-only WER
regression. Material regression is defined as more than `0.50` percentage
points. A missing Telugu-only WER measurement (no Telugu-only utterances) does
not qualify. Among qualifying configurations the highest F1 wins, with ties
broken by higher recall and then lower CPU mean latency. If none qualify, the
no-op is selected and the result is marked not accepted. The full grid,
including negative results, is always recorded.

Without `--tune`, the fixed default configuration is still gated by the same
measured qualification rules. It is never accepted unconditionally: the result
records `fixed_default_qualified` or `fixed_default_not_qualified`, and
`accepted`/`enabled` are true only when the measured default qualifies. A no-op
fallback always records `accepted=false` and `enabled=false`.

### Safety probes

`--safety-probes` accepts a private JSON file with a list of probes (or an object
containing a `probes` list). Each probe has `text`, `expectation` (`no_change` or
`change`), and optionally `probe_id`, `category`, `expected_text`,
`protected_tokens` and `protected_frequencies`. Probes are evaluated with the
selected configuration and the global protected vocabulary. When probes are
supplied, acceptance requires zero observed false substitutions on probes that
expect no change. If no probe file is supplied, the result records
`safety_probes_status="not_run"`; it never silently claims probes passed.

```bash
PYTHONPATH=backend/src python scripts/evaluate_bilingual_restoration.py \
    --predictions /path/to/dev/predictions.jsonl \
    --references /path/to/dev/references.jsonl \
    --index /path/to/private/bilingual_index.json \
    --protected-vocabulary /path/to/private/telugu_frequency.json \
    --safety-probes /path/to/private/safety_probes.json \
    --out /path/to/private/bilingual_evaluation.json \
    --audit-out /path/to/private/bilingual_audit.json \
    --tune
```

Evaluation outputs and audits contain development text and must stay outside
Git. The scripts refuse to write them inside the repository.

## 8. Non-claims

This component does not claim to:

- improve general Telugu ASR accuracy;
- solve code-switching or language identification;
- transliterate arbitrary Telugu words;
- recognize named entities;
- replace human review of transcript meaning;
- provide a production-ready correction layer.

It is an isolated research experiment. Even when the pre-registered evaluation
selects a configuration, production integration remains disabled and all
existing production defaults are preserved.
