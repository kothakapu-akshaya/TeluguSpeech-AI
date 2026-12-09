"""Scoring helpers for the conservative correction experiment.

Token alignment is deliberately separate from metric aggregation. The
overcorrection audit needs to know which raw hypothesis tokens aligned exactly
to a reference token before a correction changed them. Ambiguous alignments are
resolved deterministically (match, then substitution, then deletion, then
insertion) and the limitation is reported with the result.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class AlignmentStep:
    operation: str
    reference_index: int | None
    hypothesis_index: int | None


def align_tokens(
    reference: Sequence[str],
    hypothesis: Sequence[str],
) -> list[AlignmentStep]:
    """Return a deterministic token-level Levenshtein alignment."""
    ref = list(reference)
    hyp = list(hypothesis)
    n, m = len(ref), len(hyp)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                cost[i][j] = cost[i - 1][j - 1]
            else:
                cost[i][j] = 1 + min(
                    cost[i - 1][j - 1],
                    cost[i - 1][j],
                    cost[i][j - 1],
                )

    steps: list[AlignmentStep] = []
    i, j = n, m
    while i > 0 or j > 0:
        if (
            i > 0
            and j > 0
            and ref[i - 1] == hyp[j - 1]
            and cost[i][j] == cost[i - 1][j - 1]
        ):
            steps.append(AlignmentStep("match", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + 1:
            steps.append(AlignmentStep("substitution", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            steps.append(AlignmentStep("deletion", i - 1, None))
            i -= 1
        else:
            steps.append(AlignmentStep("insertion", None, j - 1))
            j -= 1
    steps.reverse()
    return steps


def reference_correct_hypothesis_indices(
    reference: Sequence[str],
    hypothesis: Sequence[str],
) -> set[int]:
    """Hypothesis token indices that align exactly to a reference token."""
    return {
        step.hypothesis_index
        for step in align_tokens(reference, hypothesis)
        if step.operation == "match" and step.hypothesis_index is not None
    }


def overcorrection_counts(
    reference: Sequence[str],
    raw_hypothesis: Sequence[str],
    changed_indices: Sequence[int],
) -> dict[str, int | float | None]:
    """Count corrections applied to reference-correct hypothesis tokens.

    ``changed_indices`` must refer to positions in ``raw_hypothesis``. A rate is
    ``None`` when there are no reference-correct hypothesis tokens to divide by.
    """
    matched = reference_correct_hypothesis_indices(reference, raw_hypothesis)
    changed = set(changed_indices)
    numerator = len(changed & matched)
    denominator = len(matched)
    return {
        "corrected_reference_correct_tokens": numerator,
        "reference_correct_tokens": denominator,
        "overcorrection_rate": (numerator / denominator) if denominator else None,
    }
