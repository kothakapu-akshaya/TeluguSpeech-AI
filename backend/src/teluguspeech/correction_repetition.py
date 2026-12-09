"""Bounded repeated-span artifact removal for raw ASR hypotheses (C2).

This is a research layer, not part of the production formatting-only control.
Exact repetition is not proof of a decoding loop: emphasis, rhetoric, lists and
genuine repeated speech exist. The detector therefore collapses only long,
consecutive exact runs, keeps at least one copy (two for single words) and
refuses removals above a configurable fraction of the utterance.

The raw hypothesis is never modified. ``collapse_repetitions`` returns a new
token sequence, an audit record for every applied removal, and a stable
configuration fingerprint.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

REPETITION_VERSION = "phase4-c2-repetition-v1"


class RepetitionError(ValueError):
    """Raised when repeated-span removal cannot proceed safely."""


@dataclass(frozen=True)
class RepetitionConfig:
    """Conservative parameters for repeated-span detection.

    ``n``-grams of length 1 must repeat at least four times (two are kept);
    longer ``n``-grams must repeat at least three times (one is kept). A
    removal is applied only while the cumulative removed-token count stays
    within ``max_removed_fraction`` of the utterance.
    """

    max_ngram: int = 5
    min_repeats_single: int = 4
    min_repeats_multi: int = 3
    keep_single: int = 2
    keep_multi: int = 1
    max_removed_fraction: float = 0.40

    def __post_init__(self) -> None:
        if not 1 <= self.max_ngram <= 8:
            raise RepetitionError("max_ngram must be between 1 and 8")
        if self.min_repeats_single < 2:
            raise RepetitionError("min_repeats_single must be at least 2")
        if self.min_repeats_multi < 2:
            raise RepetitionError("min_repeats_multi must be at least 2")
        if not 1 <= self.keep_single < self.min_repeats_single:
            raise RepetitionError("keep_single must be smaller than min_repeats_single")
        if not 1 <= self.keep_multi < self.min_repeats_multi:
            raise RepetitionError("keep_multi must be smaller than min_repeats_multi")
        if not 0.0 < self.max_removed_fraction <= 1.0:
            raise RepetitionError("max_removed_fraction must be in (0, 1]")

    def threshold(self, ngram: int) -> int:
        return self.min_repeats_single if ngram == 1 else self.min_repeats_multi

    def keep(self, ngram: int) -> int:
        return self.keep_single if ngram == 1 else self.keep_multi

    def fingerprint(self) -> str:
        return _fingerprint(self)


@dataclass(frozen=True)
class RepetitionResult:
    text: str
    tokens: tuple[str, ...]
    removals: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    removed_tokens: int = 0
    config_fingerprint: str = ""

    @property
    def changed(self) -> bool:
        return bool(self.removals)


def _fingerprint(config: RepetitionConfig) -> str:
    payload = {
        "version": REPETITION_VERSION,
        "config": {
            "max_ngram": config.max_ngram,
            "min_repeats_single": config.min_repeats_single,
            "min_repeats_multi": config.min_repeats_multi,
            "keep_single": config.keep_single,
            "keep_multi": config.keep_multi,
            "max_removed_fraction": config.max_removed_fraction,
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


DEFAULT_REPETITION_CONFIG = RepetitionConfig()


def collapse_tokens(
    tokens: Sequence[str],
    config: RepetitionConfig | None = None,
) -> RepetitionResult:
    """Collapse qualifying consecutive exact runs in a token sequence."""
    config = config or DEFAULT_REPETITION_CONFIG
    if isinstance(tokens, str):
        raise RepetitionError("tokens must be a sequence of tokens, not a string")
    working = [str(token) for token in tokens]
    original_length = len(working)
    max_removed = int(config.max_removed_fraction * original_length)
    removals: list[dict[str, Any]] = []
    total_removed = 0

    for ngram in range(1, config.max_ngram + 1):
        index = 0
        while index + ngram <= len(working):
            base = working[index : index + ngram]
            repeats = 1
            cursor = index + ngram
            while (
                cursor + ngram <= len(working)
                and working[cursor : cursor + ngram] == base
            ):
                repeats += 1
                cursor += ngram

            threshold = config.threshold(ngram)
            keep = config.keep(ngram)
            if repeats >= threshold:
                removed = ngram * (repeats - keep)
                within_budget = total_removed + removed <= max_removed
                keeps_content = len(working) - removed > 0
                if removed > 0 and within_budget and keeps_content:
                    original_span = " ".join(working[index:cursor])
                    replacement = " ".join(base * keep)
                    working[index:cursor] = base * keep
                    total_removed += removed
                    removals.append(
                        {
                            "rule": "collapse_repeated_span",
                            "ngram": ngram,
                            "repeats": repeats,
                            "kept": keep,
                            "removed_tokens": removed,
                            "span_start": index,
                            "span_end": cursor,
                            "original_span": original_span,
                            "replacement": replacement,
                        }
                    )
                    index += ngram * keep
                    continue
            index += 1

    return RepetitionResult(
        text=" ".join(working),
        tokens=tuple(working),
        removals=tuple(removals),
        removed_tokens=total_removed,
        config_fingerprint=config.fingerprint(),
    )


def collapse_repetitions(
    text: str,
    config: RepetitionConfig | None = None,
) -> RepetitionResult:
    """Return a whitespace-tokenized copy of ``text`` with qualifying runs collapsed."""
    if not isinstance(text, str):
        raise RepetitionError(f"hypothesis must be str, got {type(text).__name__}")
    return collapse_tokens(text.split(), config)
