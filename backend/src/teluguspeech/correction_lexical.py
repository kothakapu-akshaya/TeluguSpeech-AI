"""Corpus-driven lexical correction with conservative abstention (C3/C4).

The research layer proposes at most a small number of OOV Telugu-token
substitutions drawn from a frequency vocabulary built from authorized training
text. It never rewrites Latin text, digits, punctuation, short tokens or
negation particles. When the candidate score margin is not clearly positive the
layer abstains rather than guessing.

Vocabulary absence is not evidence that a word is wrong, and frequency is not
evidence that a candidate is correct. This module is an experiment, not a
production default.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

VOCABULARY_VERSION = "phase4-c3-slr66-frequency-v1"
LEXICAL_VERSION = "phase4-c4-lexical-v1"
VOCABULARY_SCHEMA_VERSION = 1

TELUGU_FIRST = 0x0C00
TELUGU_LAST = 0x0C7F
ZERO_WIDTH_CHARS = frozenset("\u200b\u200c\u200d\u2060\ufeff")

# Small, deliberately conservative list. A token that is exactly one of these
# particles, or one code-point edit away from one, is never corrected unless a
# future protocol revision adds a much stricter gate and an audit requirement.
NEGATION_PARTICLES = frozenset(
    {
        "కాదు",
        "కాదా",
        "కావు",
        "కాదని",
        "లేదు",
        "లేదని",
        "లేక",
        "లేకుండా",
        "లేకపోతే",
        "కాక",
        "కాకుండా",
        "కూడదు",
        "వద్దు",
    }
)


class LexicalCorrectionError(ValueError):
    """Raised when a vocabulary or correction request is unsafe or invalid."""


def is_telugu_code_point(char: str) -> bool:
    return TELUGU_FIRST <= ord(char) <= TELUGU_LAST


def is_telugu_token(token: str) -> bool:
    """True for a non-empty token made only of Telugu code points with a letter."""
    if not isinstance(token, str) or not token:
        return False
    if not all(is_telugu_code_point(char) for char in token):
        return False
    return any(unicodedata.category(char).startswith("L") for char in token)


def normalize_corpus_token(token: str) -> str | None:
    """NFC-normalize and strip punctuation/zero-width marks from a corpus token."""
    if not isinstance(token, str):
        raise LexicalCorrectionError("corpus token must be a string")
    normalized = unicodedata.normalize("NFC", token)
    # SLR66 raw references contain a literal trailing "\n" artifact in some
    # rows. Strip the documented artifact before punctuation removal so a valid
    # Telugu word is not turned into a mixed-script token.
    if normalized.endswith("\\n"):
        normalized = normalized[:-2]
    normalized = "".join(
        char
        for char in normalized
        if char not in ZERO_WIDTH_CHARS and not unicodedata.category(char).startswith("P")
    )
    return normalized if is_telugu_token(normalized) else None


def _fingerprint(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FrequencyVocabulary:
    frequencies: Mapping[str, int]
    version: str = VOCABULARY_VERSION
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.frequencies:
            raise LexicalCorrectionError("vocabulary must not be empty")
        # Defensive copies keep the frozen object genuinely immutable even if a
        # caller retains the dicts it passed in.
        object.__setattr__(self, "frequencies", dict(self.frequencies))
        object.__setattr__(self, "metadata", dict(self.metadata))
        for token, count in self.frequencies.items():
            if not is_telugu_token(token):
                raise LexicalCorrectionError(f"vocabulary token is not Telugu: {token!r}")
            if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
                raise LexicalCorrectionError(
                    f"vocabulary count for {token!r} must be a positive integer"
                )

    @property
    def size(self) -> int:
        return len(self.frequencies)

    def frequency(self, token: str) -> int:
        return int(self.frequencies.get(token, 0))

    def fingerprint(self) -> str:
        return _fingerprint(
            {
                "version": self.version,
                "frequencies": dict(sorted(self.frequencies.items())),
            }
        )

    def to_payload(self, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        merged = dict(self.metadata)
        if metadata:
            merged.update(metadata)
        return {
            "schema_version": VOCABULARY_SCHEMA_VERSION,
            "vocabulary_version": self.version,
            "vocabulary_fingerprint": self.fingerprint(),
            "metadata": dict(merged),
            "frequencies": dict(sorted(self.frequencies.items())),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> FrequencyVocabulary:
        if payload.get("schema_version") != VOCABULARY_SCHEMA_VERSION:
            raise LexicalCorrectionError(
                "unsupported vocabulary schema_version "
                f"{payload.get('schema_version')!r}"
            )
        frequencies = payload.get("frequencies")
        if not isinstance(frequencies, dict):
            raise LexicalCorrectionError("vocabulary payload is missing a frequencies object")
        metadata = payload.get("metadata", {})
        if not isinstance(metadata, dict):
            raise LexicalCorrectionError("vocabulary metadata must be an object")
        vocabulary = cls(
            frequencies={str(key): int(value) for key, value in frequencies.items()},
            version=str(payload.get("vocabulary_version", VOCABULARY_VERSION)),
            metadata=metadata,
        )
        stored_fingerprint = payload.get("vocabulary_fingerprint")
        if stored_fingerprint is not None and stored_fingerprint != vocabulary.fingerprint():
            raise LexicalCorrectionError(
                "vocabulary fingerprint does not match the loaded frequency table"
            )
        return vocabulary


def build_frequency_vocabulary(
    texts: Iterable[str],
    *,
    source: str = "unspecified training text",
    license: str = "unspecified",
    usage: str = "private research only; derived frequency artifact not for redistribution",
) -> tuple[FrequencyVocabulary, dict[str, int]]:
    """Build a Telugu frequency table from authorized training transcripts.

    The statistics are aggregate counts only; no transcript text is retained or
    returned. Callers must supply training text, never held-out references.
    """
    frequencies: Counter[str] = Counter()
    stats = {
        "utterances": 0,
        "raw_tokens": 0,
        "telugu_tokens": 0,
        "latin_tokens": 0,
        "types": 0,
        "singleton_types": 0,
    }
    for text in texts:
        if not isinstance(text, str):
            raise LexicalCorrectionError("training texts must be strings")
        stats["utterances"] += 1
        for raw_token in text.split():
            stats["raw_tokens"] += 1
            stat_token = raw_token[:-2] if raw_token.endswith("\\n") else raw_token
            if any(char.isascii() and char.isalpha() for char in stat_token):
                stats["latin_tokens"] += 1
            token = normalize_corpus_token(raw_token)
            if token is None:
                continue
            stats["telugu_tokens"] += 1
            frequencies[token] += 1

    stats["types"] = len(frequencies)
    stats["singleton_types"] = sum(1 for count in frequencies.values() if count == 1)
    metadata = {
        "source": source,
        "license": license,
        "usage": usage,
        **stats,
    }
    return FrequencyVocabulary(frequencies=dict(frequencies), metadata=metadata), stats


def _bounded_edit_distance(left: str, right: str, maximum: int) -> int | None:
    """Return code-point Levenshtein distance, or None when it exceeds ``maximum``."""
    if maximum < 0:
        raise LexicalCorrectionError("maximum edit distance must be non-negative")
    if left == right:
        return 0
    if abs(len(left) - len(right)) > maximum:
        return None
    if not left:
        return len(right) if len(right) <= maximum else None
    if not right:
        return len(left) if len(left) <= maximum else None

    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i] + [0] * len(right)
        row_minimum = current[0]
        for j, right_char in enumerate(right, start=1):
            substitution = previous[j - 1] + (left_char != right_char)
            current[j] = min(previous[j] + 1, current[j - 1] + 1, substitution)
            row_minimum = min(row_minimum, current[j])
        if row_minimum > maximum:
            return None
        previous = current
    distance = previous[-1]
    return distance if distance <= maximum else None


def edit_distance(left: str, right: str) -> int:
    """Unbounded code-point Levenshtein distance for tests and audit helpers."""
    distance = _bounded_edit_distance(left, right, max(len(left), len(right)))
    if distance is None:  # pragma: no cover - maximum always permits the true distance
        raise LexicalCorrectionError("internal edit-distance bound was too small")
    return distance


@functools.lru_cache(maxsize=100_000)
def is_protected_token(token: str) -> bool:
    """Protect negation particles and near-neighbours from substitution."""
    if token in NEGATION_PARTICLES:
        return True
    return any(
        _bounded_edit_distance(token, particle, 1) is not None
        for particle in NEGATION_PARTICLES
    )


def max_edit_distance_for_length(length: int) -> int:
    """Pre-registered distance schedule used by the ranking configuration."""
    if length <= 4:
        return 1
    if length <= 8:
        return 2
    return 3


@dataclass(frozen=True)
class LexicalConfig:
    lambda_frequency: float = 0.5
    lambda_length: float = 0.2
    lambda_context: float = 0.0
    margin: float = 0.75
    min_score: float = 0.0
    max_corrections: int = 2
    correction_fraction: float = 0.05

    def __post_init__(self) -> None:
        if self.max_corrections < 1:
            raise LexicalCorrectionError("max_corrections must be at least 1")
        if not 0.0 < self.correction_fraction <= 1.0:
            raise LexicalCorrectionError("correction_fraction must be in (0, 1]")
        if self.margin < 0:
            raise LexicalCorrectionError("margin must be non-negative")
        if self.lambda_context != 0.0:
            raise LexicalCorrectionError(
                "context scoring is disabled until independently justified on development data"
            )

    def max_edit_distance(self, token: str) -> int:
        return max_edit_distance_for_length(len(token))

    def correction_cap(self, token_count: int) -> int:
        if token_count <= 0:
            return 0
        proportional = max(1, math.ceil(self.correction_fraction * token_count))
        return min(self.max_corrections, proportional)

    def fingerprint(self) -> str:
        return _fingerprint(
            {
                "version": LEXICAL_VERSION,
                "lambda_frequency": self.lambda_frequency,
                "lambda_length": self.lambda_length,
                "lambda_context": self.lambda_context,
                "margin": self.margin,
                "min_score": self.min_score,
                "max_corrections": self.max_corrections,
                "correction_fraction": self.correction_fraction,
            }
        )


DEFAULT_LEXICAL_CONFIG = LexicalConfig()


@dataclass(frozen=True)
class LexicalResult:
    text: str
    edits: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    considered_tokens: int = 0
    applied: int = 0
    abstained_no_candidate_margin: int = 0
    abstained_margin: int = 0
    abstained_min_score: int = 0
    stopped_at_cap: bool = False
    config_fingerprint: str = ""
    vocabulary_fingerprint: str = ""

    @property
    def changed(self) -> bool:
        return bool(self.edits)


def _length_similarity(original: str, candidate: str) -> float:
    longest = max(len(original), len(candidate))
    if longest == 0:
        return 1.0
    return 1.0 - abs(len(original) - len(candidate)) / longest


def _candidate_score(
    original: str,
    candidate: str,
    distance: int,
    frequency: int,
    config: LexicalConfig,
) -> float:
    return (
        -float(distance)
        + config.lambda_frequency * math.log1p(frequency)
        + config.lambda_length * _length_similarity(original, candidate)
    )


def _is_eligible(token: str, vocabulary: FrequencyVocabulary) -> bool:
    if len(token) < 3:
        return False
    if not is_telugu_token(token):
        return False
    if token in vocabulary.frequencies:
        return False
    return not is_protected_token(token)


def _deletions(word: str, maximum: int) -> set[str]:
    """All strings obtained by deleting at most ``maximum`` code points."""
    variants = {word}
    frontier = {word}
    for _ in range(maximum):
        next_frontier: set[str] = set()
        for value in frontier:
            for index in range(len(value)):
                next_frontier.add(value[:index] + value[index + 1 :])
        variants.update(next_frontier)
        frontier = next_frontier
    return variants


class CandidateIndex:
    """Deletion-neighborhood index for fast Levenshtein candidate lookup.

    Words and queries are reduced to their deletion variants. Two strings within
    edit distance ``d`` share at least one deletion variant, so the index returns
    a small superset that is then verified with exact bounded edit distance.
    """

    def __init__(self, vocabulary: FrequencyVocabulary) -> None:
        self.vocabulary = vocabulary
        index: defaultdict[str, set[str]] = defaultdict(set)
        for word in vocabulary.frequencies:
            maximum = max_edit_distance_for_length(len(word))
            for variant in _deletions(word, maximum):
                index[variant].add(word)
        self._index = {variant: tuple(sorted(words)) for variant, words in index.items()}

    @property
    def index_entries(self) -> int:
        return len(self._index)

    def candidates(
        self,
        token: str,
        config: LexicalConfig | None = None,
    ) -> list[tuple[str, int, int]]:
        config = config or DEFAULT_LEXICAL_CONFIG
        maximum = config.max_edit_distance(token)
        pool: set[str] = set()
        for variant in _deletions(token, maximum):
            pool.update(self._index.get(variant, ()))
        candidates: list[tuple[str, int, int]] = []
        token_length = len(token)
        for candidate in pool:
            if candidate == token or abs(len(candidate) - token_length) > maximum:
                continue
            distance = _bounded_edit_distance(token, candidate, maximum)
            if distance is None or is_protected_token(candidate):
                continue
            candidates.append((candidate, distance, int(self.vocabulary.frequencies[candidate])))
        candidates.sort(key=lambda item: (-item[2], len(item[0]), item[0]))
        return candidates


def generate_candidates(
    token: str,
    vocabulary: FrequencyVocabulary,
    config: LexicalConfig | None = None,
    *,
    index: CandidateIndex | None = None,
) -> list[tuple[str, int, int]]:
    """Return ``(candidate, distance, frequency)`` for eligible OOV tokens."""
    if index is not None:
        return index.candidates(token, config)
    config = config or DEFAULT_LEXICAL_CONFIG
    maximum = config.max_edit_distance(token)
    candidates: list[tuple[str, int, int]] = []
    token_length = len(token)
    for candidate, frequency in vocabulary.frequencies.items():
        if candidate == token or abs(len(candidate) - token_length) > maximum:
            continue
        distance = _bounded_edit_distance(token, candidate, maximum)
        if distance is None or is_protected_token(candidate):
            continue
        candidates.append((candidate, distance, int(frequency)))
    candidates.sort(key=lambda item: (-item[2], len(item[0]), item[0]))
    return candidates


def correct_lexical_text(
    text: str,
    vocabulary: FrequencyVocabulary,
    config: LexicalConfig | None = None,
    *,
    candidate_cache: dict[tuple[int, str, int], list[tuple[str, int, int]]] | None = None,
    candidate_index: CandidateIndex | None = None,
) -> LexicalResult:
    """Apply at most a bounded number of high-margin OOV token substitutions.

    ``candidate_cache`` is an evaluation-only optimisation so a parameter grid
    can reuse the same edit-distance search across scoring configurations.
    """
    if not isinstance(text, str):
        raise LexicalCorrectionError(f"hypothesis must be str, got {type(text).__name__}")
    config = config or DEFAULT_LEXICAL_CONFIG

    tokens = text.split()
    cap = config.correction_cap(len(tokens))
    edits: list[dict[str, Any]] = []
    considered = 0
    abstained_no_candidate_margin = 0
    abstained_margin = 0
    abstained_min_score = 0
    stopped_at_cap = False
    if cap:
        for index, token in enumerate(tokens):
            if not _is_eligible(token, vocabulary):
                continue
            considered += 1
            cache_key = (id(vocabulary), token, config.max_edit_distance(token))
            if candidate_cache is not None and cache_key in candidate_cache:
                candidates = candidate_cache[cache_key]
            else:
                candidates = generate_candidates(
                    token,
                    vocabulary,
                    config,
                    index=candidate_index,
                )
                if candidate_cache is not None:
                    candidate_cache[cache_key] = candidates
            if len(candidates) < 2:
                abstained_no_candidate_margin += 1
                continue
            scored = [
                (
                    _candidate_score(token, candidate, distance, frequency, config),
                    candidate,
                    distance,
                    frequency,
                )
                for candidate, distance, frequency in candidates
            ]
            scored.sort(key=lambda item: (-item[0], item[1]))
            top = scored[0]
            second = scored[1]
            if top[0] - second[0] < config.margin:
                abstained_margin += 1
                continue
            if top[0] < config.min_score:
                abstained_min_score += 1
                continue
            if is_protected_token(top[1]):
                continue
            edits.append(
                {
                    "rule": "lexical_substitution",
                    "position": index,
                    "original": token,
                    "replacement": top[1],
                    "distance": top[2],
                    "score": round(top[0], 6),
                    "second_score": round(second[0], 6),
                    "margin": round(top[0] - second[0], 6),
                    "candidate_frequency": top[3],
                }
            )
            tokens[index] = top[1]
            if len(edits) >= cap:
                stopped_at_cap = True
                break

    return LexicalResult(
        text=" ".join(tokens),
        edits=tuple(edits),
        considered_tokens=considered,
        applied=len(edits),
        abstained_no_candidate_margin=abstained_no_candidate_margin,
        abstained_margin=abstained_margin,
        abstained_min_score=abstained_min_score,
        stopped_at_cap=stopped_at_cap,
        config_fingerprint=config.fingerprint(),
        vocabulary_fingerprint=vocabulary.fingerprint(),
    )
