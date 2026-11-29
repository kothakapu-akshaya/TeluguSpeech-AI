"""WER/CER with explicit alignment counts and no runtime dependency.

The implementation is deliberately small and auditable. It is cross-checked
against ``jiwer`` in the test suite, but ``jiwer`` is not required at runtime.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from teluguspeech.config import NormalizationConfig
from teluguspeech.textnorm import (
    char_tokens,
    normalize_pair,
    normalize_text,
    word_tokens,
)


class MetricError(ValueError):
    """Raised when a metric is undefined (for example, an empty reference)."""


@dataclass(frozen=True)
class EditCounts:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    ref_len: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    def to_dict(self) -> dict[str, int]:
        return {**asdict(self), "errors": self.errors}

    def __add__(self, other: EditCounts) -> EditCounts:
        return EditCounts(
            substitutions=self.substitutions + other.substitutions,
            deletions=self.deletions + other.deletions,
            insertions=self.insertions + other.insertions,
            ref_len=self.ref_len + other.ref_len,
        )

    @classmethod
    def from_dict(cls, data: dict[str, int]) -> EditCounts:
        return cls(
            substitutions=int(data["substitutions"]),
            deletions=int(data["deletions"]),
            insertions=int(data["insertions"]),
            ref_len=int(data["ref_len"]),
        )


def edit_counts(reference: Sequence[str], hypothesis: Sequence[str]) -> EditCounts:
    """Levenshtein alignment counts between two token sequences.

    Ties prefer match, then substitution, then deletion, then insertion. The
    total error count (and therefore WER/CER) is independent of that choice.
    """
    ref = list(reference)
    hyp = list(hypothesis)
    n, m = len(ref), len(hyp)

    # cost[i][j] = edit distance between ref[:i] and hyp[:j]
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        ref_token = ref[i - 1]
        row, prev = cost[i], cost[i - 1]
        for j in range(1, m + 1):
            if ref_token == hyp[j - 1]:
                row[j] = prev[j - 1]
            else:
                row[j] = 1 + min(prev[j - 1], prev[j], row[j - 1])

    substitutions = deletions = insertions = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and cost[i][j] == cost[i - 1][j - 1]:
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + 1:
            substitutions += 1
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1

    return EditCounts(
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        ref_len=n,
    )


def _rate(counts: EditCounts) -> float | None:
    if counts.ref_len == 0:
        return None
    return counts.errors / counts.ref_len


def wer(
    reference: str,
    hypothesis: str,
    cfg: NormalizationConfig | None = None,
) -> float:
    """Word error rate after normalization. Raises on an empty reference."""
    cfg = cfg or NormalizationConfig()
    counts = edit_counts(
        word_tokens(normalize_text(reference, cfg)),
        word_tokens(normalize_text(hypothesis, cfg)),
    )
    rate = _rate(counts)
    if rate is None:
        raise MetricError("WER is undefined for an empty reference")
    return rate


def cer(
    reference: str,
    hypothesis: str,
    cfg: NormalizationConfig | None = None,
) -> float:
    """Character error rate after normalization. Raises on an empty reference."""
    cfg = cfg or NormalizationConfig()
    counts = edit_counts(
        char_tokens(normalize_text(reference, cfg), keep_spaces=cfg.cer_keep_spaces),
        char_tokens(normalize_text(hypothesis, cfg), keep_spaces=cfg.cer_keep_spaces),
    )
    rate = _rate(counts)
    if rate is None:
        raise MetricError("CER is undefined for an empty reference")
    return rate


def score_pair(
    reference: str,
    hypothesis: str,
    cfg: NormalizationConfig | None = None,
    utt_id: str | None = None,
) -> dict[str, Any]:
    """Score one utterance and retain originals, normalized text, and counts."""
    cfg = cfg or NormalizationConfig()
    pair = normalize_pair(reference, hypothesis, cfg)

    wer_counts = edit_counts(
        word_tokens(pair["reference_normalized"]),
        word_tokens(pair["hypothesis_normalized"]),
    )
    cer_counts = edit_counts(
        char_tokens(pair["reference_normalized"], keep_spaces=cfg.cer_keep_spaces),
        char_tokens(pair["hypothesis_normalized"], keep_spaces=cfg.cer_keep_spaces),
    )

    record: dict[str, Any] = {
        "reference_original": pair["reference_original"],
        "hypothesis_original": pair["hypothesis_original"],
        "reference_normalized": pair["reference_normalized"],
        "hypothesis_normalized": pair["hypothesis_normalized"],
        "wer": _rate(wer_counts),
        "cer": _rate(cer_counts),
        "wer_counts": wer_counts.to_dict(),
        "cer_counts": cer_counts.to_dict(),
        "reference_words": len(word_tokens(pair["reference_normalized"])),
        "reference_chars": len(
            char_tokens(pair["reference_normalized"], keep_spaces=cfg.cer_keep_spaces)
        ),
    }
    if utt_id is not None:
        record["utt_id"] = utt_id
    return record


def aggregate_scores(per_utterance: list[dict[str, Any]]) -> dict[str, Any]:
    """Micro-average WER and CER across utterances.

    Micro-averaging (sum errors / sum reference units) is used instead of
    averaging per-utterance rates, so short utterances do not dominate.
    """
    if not per_utterance:
        raise MetricError("cannot aggregate an empty list of scores")

    wer_total = EditCounts()
    cer_total = EditCounts()
    for record in per_utterance:
        wer_total = wer_total + EditCounts.from_dict(record["wer_counts"])
        cer_total = cer_total + EditCounts.from_dict(record["cer_counts"])

    if wer_total.ref_len == 0 or cer_total.ref_len == 0:
        raise MetricError("corpus WER/CER is undefined: total reference length is zero")

    return {
        "utterances": len(per_utterance),
        "wer": wer_total.errors / wer_total.ref_len,
        "cer": cer_total.errors / cer_total.ref_len,
        "wer_counts": wer_total.to_dict(),
        "cer_counts": cer_total.to_dict(),
    }
