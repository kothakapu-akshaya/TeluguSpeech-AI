"""Closed-vocabulary native-to-Latin transcript restoration (Phase 5).

The module restores a small, licensed set of English loanwords that an ASR
system emitted in Telugu script. It is deliberately *not* a code-switch ASR
model and it does not translate. A candidate is only proposed when a native
token has an entry in a transliteration index built from authorized
Aksharantar Telugu training pairs and a licensed English wordlist.

This is an isolated research component. It is not part of the production
correction pipeline and callers must opt in explicitly. Raw text is always
retained verbatim in the result so an experiment can compare raw and restored
transcripts.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from teluguspeech.config import NormalizationConfig
from teluguspeech.correction_eval import align_tokens
from teluguspeech.correction_lexical import is_telugu_code_point
from teluguspeech.textnorm import normalize_text

BILINGUAL_VERSION = "phase5-b2-bilingual-restoration-v1"
INDEX_SCHEMA_VERSION = 1
MAX_CANDIDATE_DEPTH = 5

ZERO_WIDTH_CHARS = frozenset("\u200b\u200c\u200d\u2060\ufeff")
_TOKEN_RE = re.compile(r"\s+|\S+")
_MIN_NATIVE_LENGTH = 3
_MIN_ROMAN_LENGTH = 2


class BilingualError(ValueError):
    """Raised when an index, configuration or restoration request is invalid."""


def _fingerprint(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _strip_punctuation(value: str) -> str:
    return "".join(char for char in value if not unicodedata.category(char).startswith("P"))


def _is_telugu_letter_or_mark(char: str) -> bool:
    """True for a Telugu letter or combining mark (not digits/other characters)."""
    if not is_telugu_code_point(char):
        return False
    return unicodedata.category(char)[0] in {"L", "M"}


def _is_telugu_word(token: str) -> bool:
    """True when a token is Telugu letters/marks only and contains a letter."""
    return (
        bool(token)
        and all(_is_telugu_letter_or_mark(char) for char in token)
        and any(unicodedata.category(char).startswith("L") for char in token)
    )


def normalize_native_token(token: str) -> str | None:
    """Return a canonical Telugu token, or ``None`` when it is not eligible.

    NFC normalization is applied, zero-width characters and punctuation are
    removed, and the result must be entirely Telugu letters and combining marks
    (no digits or other characters), contain a letter, and be at least three
    code points long.
    """
    if not isinstance(token, str):
        raise BilingualError("native token must be a string")
    normalized = unicodedata.normalize("NFC", token)
    normalized = "".join(char for char in normalized if char not in ZERO_WIDTH_CHARS)
    normalized = _strip_punctuation(normalized)
    if len(normalized) < _MIN_NATIVE_LENGTH:
        return None
    return normalized if _is_telugu_word(normalized) else None


def normalize_roman_candidate(token: str) -> str | None:
    """Return a lower-case ASCII alphabetic candidate, or ``None``."""
    if not isinstance(token, str):
        raise BilingualError("roman candidate must be a string")
    normalized = unicodedata.normalize("NFC", token).lower()
    if len(normalized) < _MIN_ROMAN_LENGTH:
        return None
    if not normalized.isascii() or not normalized.isalpha():
        return None
    return normalized


def _validate_native_key(token: str) -> None:
    if not isinstance(token, str) or not _is_telugu_word(token):
        raise BilingualError(f"index native token is not Telugu: {token!r}")
    if len(token) < _MIN_NATIVE_LENGTH:
        raise BilingualError(f"index native token is too short: {token!r}")


def _validate_candidate_key(token: str) -> None:
    if normalize_roman_candidate(token) != token:
        raise BilingualError(f"index candidate is not a normalized ASCII word: {token!r}")


def _validate_frequency(value: Any, *, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise BilingualError(f"{label} frequency must be a positive integer")
    return value


@dataclass(frozen=True)
class BilingualIndex:
    """Native token -> ranked English candidate frequencies.

    ``entries`` and every nested candidate mapping are exposed as read-only
    ``MappingProxyType`` views. The cached index and provenance fingerprints are
    computed once in ``__post_init__`` so repeated lookups and restores never
    recompute a whole-index hash.
    """

    entries: Mapping[str, Mapping[str, int]]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    version: str = BILINGUAL_VERSION
    _cached_fingerprint: str = field(init=False, repr=False, compare=False)
    _cached_provenance_fingerprint: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.entries, Mapping):
            raise BilingualError("index entries must be a mapping")
        # Deep copies keep the frozen object immutable even when a caller later
        # mutates the nested dicts it passed in.
        entries: dict[str, Mapping[str, int]] = {}
        for native, candidates in self.entries.items():
            _validate_native_key(native)
            if not isinstance(candidates, Mapping):
                raise BilingualError(f"candidates for {native!r} must be a mapping")
            copied: dict[str, int] = {}
            for candidate, frequency in candidates.items():
                _validate_candidate_key(candidate)
                copied[candidate] = _validate_frequency(frequency, label=f"candidate {candidate!r}")
            if not copied:
                raise BilingualError(f"index entry for {native!r} has no candidates")
            entries[native] = MappingProxyType(copied)
        metadata = copy.deepcopy(dict(self.metadata))
        object.__setattr__(self, "entries", MappingProxyType(entries))
        object.__setattr__(self, "metadata", MappingProxyType(metadata))
        object.__setattr__(
            self,
            "_cached_fingerprint",
            _compute_index_fingerprint(self.version, self.entries, metadata),
        )
        object.__setattr__(
            self,
            "_cached_provenance_fingerprint",
            _compute_provenance_fingerprint(self.version, metadata),
        )

    @property
    def size(self) -> int:
        """Number of distinct native token entries."""
        return len(self.entries)

    @property
    def candidate_pairs(self) -> int:
        return sum(len(candidates) for candidates in self.entries.values())

    def fingerprint(self) -> str:
        """Cached identity of entries, version and provenance metadata."""
        return self._cached_fingerprint

    def provenance_fingerprint(self) -> str:
        """Cached identity of version and provenance metadata only."""
        return self._cached_provenance_fingerprint

    def to_payload(self, extra_metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        merged = dict(self.metadata)
        if extra_metadata:
            merged.update(extra_metadata)
        return {
            "schema_version": INDEX_SCHEMA_VERSION,
            "index_version": self.version,
            "index_fingerprint": _compute_index_fingerprint(self.version, self.entries, merged),
            "provenance_fingerprint": _compute_provenance_fingerprint(self.version, merged),
            "metadata": dict(merged),
            "entries": _entries_payload(self.entries),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> BilingualIndex:
        if payload.get("schema_version") != INDEX_SCHEMA_VERSION:
            raise BilingualError(
                f"unsupported index schema_version {payload.get('schema_version')!r}"
            )
        entries = payload.get("entries")
        if not isinstance(entries, dict):
            raise BilingualError("index payload is missing an entries object")
        metadata = payload.get("metadata", {})
        if not isinstance(metadata, dict):
            raise BilingualError("index metadata must be an object")
        stored_candidate_depth = metadata.get("candidate_depth")
        if stored_candidate_depth is not None and (
            not isinstance(stored_candidate_depth, int)
            or isinstance(stored_candidate_depth, bool)
            or stored_candidate_depth < 1
            or stored_candidate_depth > MAX_CANDIDATE_DEPTH
        ):
            raise BilingualError(
                f"index candidate_depth must be between 1 and {MAX_CANDIDATE_DEPTH}"
            )
        validated: dict[str, dict[str, int]] = {}
        for native, candidates in entries.items():
            if not isinstance(candidates, dict):
                raise BilingualError(f"candidates for {native!r} must be an object")
            if len(candidates) > MAX_CANDIDATE_DEPTH:
                raise BilingualError(
                    f"index entry for {native!r} exceeds candidate depth {MAX_CANDIDATE_DEPTH}"
                )
            validated[str(native)] = {
                str(candidate): _validate_frequency(frequency, label=f"candidate {candidate!r}")
                for candidate, frequency in candidates.items()
            }
        index = cls(
            entries=validated,
            metadata=metadata,
            version=str(payload.get("index_version", BILINGUAL_VERSION)),
        )
        stored_fingerprint = payload.get("index_fingerprint")
        if not isinstance(stored_fingerprint, str) or not stored_fingerprint:
            raise BilingualError("index payload is missing index_fingerprint")
        if stored_fingerprint != index.fingerprint():
            raise BilingualError("index fingerprint does not match the loaded entries")
        stored_provenance = payload.get("provenance_fingerprint")
        if stored_provenance is not None and stored_provenance != index.provenance_fingerprint():
            raise BilingualError("index provenance fingerprint does not match the loaded metadata")
        return index

    def lookup(self, native_token: str) -> tuple[tuple[str, int], ...]:
        """Return ``(candidate, frequency)`` sorted by frequency then spelling."""
        candidates = self.entries.get(native_token)
        if not candidates:
            return ()
        ordered = sorted(candidates.items(), key=lambda item: (-item[1], item[0]))
        return tuple(ordered)


def _entries_payload(entries: Mapping[str, Mapping[str, int]]) -> dict[str, dict[str, int]]:
    return {
        native: dict(sorted(candidates.items())) for native, candidates in sorted(entries.items())
    }


def _compute_index_fingerprint(
    version: str,
    entries: Mapping[str, Mapping[str, int]],
    metadata: Mapping[str, Any],
) -> str:
    return _fingerprint(
        {
            "version": version,
            "entries": _entries_payload(entries),
            "metadata": dict(metadata),
        }
    )


def _compute_provenance_fingerprint(version: str, metadata: Mapping[str, Any]) -> str:
    return _fingerprint({"version": version, "metadata": dict(metadata)})


@dataclass(frozen=True)
class RestorationConfig:
    """Conservative acceptance thresholds for native-to-Latin restoration."""

    margin: float = 0.5
    min_score: float = 0.0
    max_replacements: int = 3
    candidate_depth: int = MAX_CANDIDATE_DEPTH
    weight_match: float = 1.0
    weight_frequency: float = 0.3
    weight_length: float = 0.1
    context_min_telugu_frequency: int = 2
    _cached_fingerprint: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.margin < 0:
            raise BilingualError("margin must be non-negative")
        if self.max_replacements < 1:
            raise BilingualError("max_replacements must be at least 1")
        if self.candidate_depth < 1:
            raise BilingualError("candidate_depth must be at least 1")
        if self.candidate_depth > MAX_CANDIDATE_DEPTH:
            raise BilingualError(f"candidate_depth must not exceed {MAX_CANDIDATE_DEPTH}")
        if self.weight_match < 0 or self.weight_frequency < 0 or self.weight_length < 0:
            raise BilingualError("scoring weights must be non-negative")
        if self.context_min_telugu_frequency < 0:
            raise BilingualError("context_min_telugu_frequency must be non-negative")
        object.__setattr__(
            self,
            "_cached_fingerprint",
            _fingerprint(
                {
                    "version": BILINGUAL_VERSION,
                    "margin": self.margin,
                    "min_score": self.min_score,
                    "max_replacements": self.max_replacements,
                    "candidate_depth": self.candidate_depth,
                    "weight_match": self.weight_match,
                    "weight_frequency": self.weight_frequency,
                    "weight_length": self.weight_length,
                    "context_min_telugu_frequency": self.context_min_telugu_frequency,
                }
            ),
        )

    def fingerprint(self) -> str:
        """Cached configuration fingerprint (computed once at construction)."""
        return self._cached_fingerprint


DEFAULT_RESTORATION_CONFIG = RestorationConfig()


@dataclass(frozen=True)
class RestorationResult:
    raw_text: str
    text: str
    edits: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    considered_tokens: int = 0
    applied: int = 0
    abstained_no_candidate: int = 0
    abstained_margin: int = 0
    abstained_min_score: int = 0
    abstained_protected: int = 0
    abstained_duplicate: int = 0
    cap_limited: bool = False
    config_fingerprint: str = ""
    index_fingerprint: str = ""

    @property
    def changed(self) -> bool:
        return bool(self.edits)


def _length_similarity(native: str, candidate: str) -> float:
    longest = max(len(native), len(candidate))
    if longest == 0:
        return 1.0
    return min(len(native), len(candidate)) / longest


def _candidate_score(
    native: str,
    candidate: str,
    frequency: int,
    config: RestorationConfig,
) -> float:
    # The index is a transliteration lexicon, so every retained pair is an
    # attested native->Latin mapping. Match strength is therefore 1.0 for an
    # indexed pair; it is not an acoustic or semantic similarity estimate.
    return (
        config.weight_match * 1.0
        + config.weight_frequency * math.log1p(frequency)
        + config.weight_length * _length_similarity(native, candidate)
    )


def _is_punctuation_or_zero_width(char: str) -> bool:
    return char in ZERO_WIDTH_CHARS or unicodedata.category(char).startswith("P")


def _split_affixes(token: str) -> tuple[str, str, str]:
    start = 0
    while start < len(token) and _is_punctuation_or_zero_width(token[start]):
        start += 1
    end = len(token)
    while end > start and _is_punctuation_or_zero_width(token[end - 1]):
        end -= 1
    return token[:start], token[start:end], token[end:]


def _latin_tokens(text: str) -> set[str]:
    """Standalone ASCII-letter tokens (not Latin substrings of mixed tokens)."""
    tokens: set[str] = set()
    for part in _TOKEN_RE.findall(text):
        if part.isspace():
            continue
        _, core, _ = _split_affixes(part)
        core = "".join(char for char in core if char not in ZERO_WIDTH_CHARS)
        core = _strip_punctuation(core)
        if core.isascii() and core.isalpha():
            tokens.add(core.lower())
    return tokens


def restore_text(
    text: str,
    index: BilingualIndex,
    config: RestorationConfig = DEFAULT_RESTORATION_CONFIG,
    protected_frequencies: Mapping[str, int] | None = None,
    protected_tokens: Iterable[str] = (),
) -> RestorationResult:
    """Restore at most ``config.max_replacements`` supported native tokens.

    Whitespace and punctuation are preserved byte-for-byte; only the eligible
    core of a replaced token changes. The raw text is returned unchanged in
    ``raw_text``.
    """
    if not isinstance(text, str):
        raise BilingualError(f"text must be str, got {type(text).__name__}")
    if not isinstance(index, BilingualIndex):
        raise BilingualError("index must be a BilingualIndex")
    if not isinstance(config, RestorationConfig):
        raise BilingualError("config must be a RestorationConfig")
    if protected_frequencies is not None and not isinstance(protected_frequencies, Mapping):
        raise BilingualError("protected_frequencies must be a mapping")
    if protected_frequencies is not None:
        for token, frequency in protected_frequencies.items():
            if not isinstance(token, str):
                raise BilingualError("protected_frequencies tokens must be strings")
            _validate_frequency(frequency, label=f"protected token {token!r}")

    protected: set[str] = set()
    for token in protected_tokens:
        if not isinstance(token, str):
            raise BilingualError("protected tokens must be strings")
        protected.add(token)
        normalized = normalize_native_token(token)
        if normalized is not None:
            protected.add(normalized)

    latin_in_raw = _latin_tokens(text)
    parts = _TOKEN_RE.findall(text)
    edits: list[dict[str, Any]] = []
    considered = 0
    abstained_no_candidate = 0
    abstained_margin = 0
    abstained_min_score = 0
    abstained_protected = 0
    abstained_duplicate = 0
    cap_limited = False
    token_position = -1

    for position, part in enumerate(parts):
        if part.isspace():
            continue
        token_position += 1
        prefix, core, suffix = _split_affixes(part)
        core_without_zero_width = "".join(char for char in core if char not in ZERO_WIDTH_CHARS)
        normalized = normalize_native_token(core_without_zero_width)
        if normalized is None:
            continue
        # Do not replace tokens with internal punctuation or mixed scripts: the
        # normalized form must be exactly the punctuation-free core.
        if normalized != core_without_zero_width:
            continue

        considered += 1
        if normalized in protected or part in protected:
            abstained_protected += 1
            continue
        if (
            protected_frequencies is not None
            and config.context_min_telugu_frequency > 0
            and int(protected_frequencies.get(normalized, 0)) >= config.context_min_telugu_frequency
        ):
            abstained_protected += 1
            continue

        candidates = index.lookup(normalized)[: config.candidate_depth]
        if not candidates:
            abstained_no_candidate += 1
            continue

        scored = [
            (_candidate_score(normalized, candidate, frequency, config), candidate, frequency)
            for candidate, frequency in candidates
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        top_score, top_candidate, top_frequency = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else float("-inf")
        margin = top_score - second_score

        if top_score < config.min_score:
            abstained_min_score += 1
            continue
        if margin < config.margin:
            abstained_margin += 1
            continue
        if top_candidate in latin_in_raw:
            # A context safeguard: do not add a Latin token the raw transcript
            # already contains, which would duplicate an English word.
            abstained_duplicate += 1
            continue
        if len(edits) >= config.max_replacements:
            cap_limited = True
            continue

        replacement = prefix + top_candidate + suffix
        edits.append(
            {
                "rule": "bilingual_restoration",
                "position": token_position,
                "index": token_position,
                "raw_token": part,
                "original": part,
                "candidate": top_candidate,
                "replacement": replacement,
                "score": round(top_score, 6),
                "margin": round(margin, 6) if math.isfinite(margin) else None,
                "frequency": top_frequency,
                "candidate_count": len(candidates),
            }
        )
        parts[position] = replacement
        latin_in_raw.add(top_candidate)

    return RestorationResult(
        raw_text=text,
        text="".join(parts),
        edits=tuple(edits),
        considered_tokens=considered,
        applied=len(edits),
        abstained_no_candidate=abstained_no_candidate,
        abstained_margin=abstained_margin,
        abstained_min_score=abstained_min_score,
        abstained_protected=abstained_protected,
        abstained_duplicate=abstained_duplicate,
        cap_limited=cap_limited,
        config_fingerprint=config.fingerprint(),
        index_fingerprint=index.fingerprint(),
    )


def build_bilingual_index(
    rows: Iterable[Mapping[str, Any]],
    english_words: Iterable[str],
    *,
    candidate_depth: int = MAX_CANDIDATE_DEPTH,
    source_label: str,
    split_label: str,
    aksharantar_license_label: str,
    english_license_label: str,
    extra_metadata: Mapping[str, Any] | None = None,
) -> tuple[BilingualIndex, dict[str, Any]]:
    """Build a closed-vocabulary index from Aksharantar-like rows.

    ``rows`` must be an iterable of mappings with ``native word`` and
    ``english word`` keys (Aksharantar JSONL shape). ``english_words`` is the
    licensed English vocabulary; candidates outside it are discarded. Only
    aggregate counts are returned.

    ``source_label``, ``split_label`` and both license labels are explicit
    caller attestations. They are recorded verbatim in the index metadata; the
    builder does not infer or verify a license or split.
    """
    if candidate_depth < 1:
        raise BilingualError("candidate_depth must be at least 1")
    if candidate_depth > MAX_CANDIDATE_DEPTH:
        raise BilingualError(f"candidate_depth must not exceed {MAX_CANDIDATE_DEPTH}")
    for label_name, label_value in (
        ("source_label", source_label),
        ("split_label", split_label),
        ("aksharantar_license_label", aksharantar_license_label),
        ("english_license_label", english_license_label),
    ):
        if not isinstance(label_value, str) or not label_value.strip():
            raise BilingualError(f"{label_name} must be a non-empty attestation string")

    english_vocabulary: set[str] = set()
    for word in english_words:
        if not isinstance(word, str):
            raise BilingualError("English vocabulary entries must be strings")
        normalized = normalize_roman_candidate(word)
        if normalized is not None:
            english_vocabulary.add(normalized)

    pair_counts: Counter[tuple[str, str]] = Counter()
    stats: dict[str, Any] = {
        "rows_read": 0,
        "rows_with_valid_native": 0,
        "rows_with_valid_candidate": 0,
        "valid_pairs": 0,
        "invalid_native": 0,
        "invalid_candidate": 0,
        "candidate_not_in_english_vocabulary": 0,
        "english_vocabulary_size": len(english_vocabulary),
        "candidate_depth": candidate_depth,
    }
    sources: Counter[str] = Counter()

    for row in rows:
        stats["rows_read"] += 1
        if not isinstance(row, Mapping):
            raise BilingualError("index rows must be mappings")
        source = row.get("source")
        if isinstance(source, str) and source:
            sources[source] += 1
        native_value = row.get("native word")
        native = normalize_native_token(native_value) if isinstance(native_value, str) else None
        if native is None:
            stats["invalid_native"] += 1
            continue
        stats["rows_with_valid_native"] += 1
        candidate_value = row.get("english word")
        candidate = (
            normalize_roman_candidate(candidate_value) if isinstance(candidate_value, str) else None
        )
        if candidate is None:
            stats["invalid_candidate"] += 1
            continue
        stats["rows_with_valid_candidate"] += 1
        if candidate not in english_vocabulary:
            stats["candidate_not_in_english_vocabulary"] += 1
            continue
        pair_counts[(native, candidate)] += 1

    candidates_by_native: defaultdict[str, list[tuple[str, int]]] = defaultdict(list)
    for (native, candidate), count in pair_counts.items():
        candidates_by_native[native].append((candidate, count))

    entries: dict[str, dict[str, int]] = {}
    kept_pairs = 0
    dropped_pairs = 0
    for native, candidates in candidates_by_native.items():
        ordered = sorted(candidates, key=lambda item: (-item[1], item[0]))
        kept = ordered[:candidate_depth]
        dropped_pairs += len(ordered) - len(kept)
        kept_pairs += len(kept)
        entries[native] = dict(kept)

    stats.update(
        {
            "valid_pairs": sum(pair_counts.values()),
            "native_types": len(entries),
            "distinct_native_types": len(candidates_by_native),
            "distinct_candidates": len({candidate for _, candidate in pair_counts}),
            "candidate_pairs_total": sum(pair_counts.values()),
            "candidate_pairs_kept": kept_pairs,
            "candidate_pairs_dropped_by_depth": dropped_pairs,
            "index_native_types": len(entries),
            "sources": dict(sorted(sources.items())),
        }
    )
    metadata: dict[str, Any] = dict(extra_metadata or {})
    metadata.update(
        {
            "source_label": source_label,
            "split_label": split_label,
            "license_labels": {
                "aksharantar": aksharantar_license_label,
                "english_wordlist": english_license_label,
            },
            "labels_supplied_by_caller": True,
            "candidate_depth": candidate_depth,
            "usage": "private research only; derived index not for redistribution",
            **stats,
        }
    )
    return BilingualIndex(entries=entries, metadata=metadata), stats


def _normalized_token_sequence(
    text: str,
    cfg: NormalizationConfig,
) -> tuple[list[str], list[bool], dict[int, int]]:
    tokens: list[str] = []
    english: list[bool] = []
    raw_to_normalized: dict[int, int] = {}
    for raw_index, raw_token in enumerate(text.split()):
        normalized = normalize_text(raw_token, cfg)
        if not normalized:
            continue
        raw_to_normalized[raw_index] = len(tokens)
        tokens.append(normalized)
        english.append(normalized.isascii() and normalized.isalpha())
    return tokens, english, raw_to_normalized


def english_token_instances(
    text: str,
    cfg: NormalizationConfig | None = None,
) -> list[str]:
    """Case-insensitive Latin-script token instances in a reference."""
    cfg = cfg or NormalizationConfig()
    tokens, english, _ = _normalized_token_sequence(text, cfg)
    return [token for token, is_english in zip(tokens, english, strict=True) if is_english]


def restoration_alignment_counts(
    reference: str,
    raw_hypothesis: str,
    restored_hypothesis: str,
    edits: Sequence[Mapping[str, Any]],
    cfg: NormalizationConfig | None = None,
) -> dict[str, Any]:
    """Score restoration decisions against a reference with conservative FP.

    ``restored_true_positives`` are decisions that align to the matching
    reference English token. ``preserved_english_instances`` are expected
    English instances already correct in the raw hypothesis (not restoration
    decisions). ``false_negatives`` are expected English instances that are
    neither restored nor already correct, including ASR omissions.

    Protocol ``recall`` is over all expected English instances:
    ``(restored_tp + preserved) / expected``. ``restoration_recall`` is the
    target-restoration recall ``restored_tp / (restored_tp + false_negatives)``
    and is ``None`` when there are no restoration targets. Precision remains
    ``restored_tp / (restored_tp + false_positives)``.

    The restored hypothesis is aligned directly, and every edit must agree with
    the restored token at its position, so metrics cannot drift from stale edit
    records. Alignment is the deterministic token-level Levenshtein alignment;
    decisions that cannot be mapped to a reference position are reported as
    ``unmapped_decision_count`` rather than as measured ambiguity.
    """
    cfg = cfg or NormalizationConfig()
    if not isinstance(restored_hypothesis, str):
        raise BilingualError("restored hypothesis must be a string")
    ref_tokens, ref_english, _ = _normalized_token_sequence(reference, cfg)
    raw_tokens, _, _ = _normalized_token_sequence(raw_hypothesis, cfg)
    restored_tokens, _, restored_map = _normalized_token_sequence(restored_hypothesis, cfg)

    raw_steps = align_tokens(ref_tokens, raw_tokens)
    expected_indices = {index for index, flag in enumerate(ref_english) if flag}
    already_correct = {
        step.reference_index
        for step in raw_steps
        if step.operation == "match"
        and step.reference_index is not None
        and step.reference_index in expected_indices
    }

    restored_steps = align_tokens(ref_tokens, restored_tokens)
    step_by_restored = {
        step.hypothesis_index: step for step in restored_steps if step.hypothesis_index is not None
    }

    tp = 0
    fp = 0
    telugu_only_false_substitutions = 0
    unmapped_decision_count = 0
    covered_targets: set[int] = set()
    restored_types: set[str] = set()
    false_types: set[str] = set()

    for edit in edits:
        position = edit.get("position")
        candidate_value = edit.get("candidate", edit.get("replacement"))
        candidate = (
            normalize_roman_candidate(candidate_value) if isinstance(candidate_value, str) else None
        )
        if candidate is None:
            fp += 1
            unmapped_decision_count += 1
            telugu_only_false_substitutions += 1
            continue
        normalized_position = restored_map.get(position) if isinstance(position, int) else None
        if normalized_position is None:
            fp += 1
            unmapped_decision_count += 1
            telugu_only_false_substitutions += 1
            continue
        step = step_by_restored.get(normalized_position)
        if step is None or step.reference_index is None:
            fp += 1
            unmapped_decision_count += 1
            telugu_only_false_substitutions += 1
            continue
        ref_index = step.reference_index
        aligned_reference = ref_tokens[ref_index]
        if restored_tokens[normalized_position] != candidate:
            # The edit record is stale relative to the restored text.
            fp += 1
            false_types.add(candidate)
            if not ref_english[ref_index]:
                telugu_only_false_substitutions += 1
            continue
        if ref_index in already_correct:
            # The raw hypothesis was already correct; a duplicate restoration is
            # never a true positive even if the surfaces happen to match.
            fp += 1
            false_types.add(candidate)
            continue
        if ref_index in covered_targets:
            # Multiple decisions cannot claim the same reference token.
            fp += 1
            false_types.add(candidate)
            continue
        if (
            step.operation in {"match", "substitution"}
            and ref_english[ref_index]
            and aligned_reference == candidate
        ):
            tp += 1
            covered_targets.add(ref_index)
            restored_types.add(candidate)
        else:
            fp += 1
            false_types.add(candidate)
            if not ref_english[ref_index]:
                telugu_only_false_substitutions += 1

    target_indices = expected_indices - already_correct
    false_negatives = len(expected_indices - already_correct - covered_targets)
    expected_types = {ref_tokens[index] for index in expected_indices}
    already_correct_types = {ref_tokens[index] for index in already_correct}
    target_types = expected_types - already_correct_types
    missed_types = target_types - restored_types
    restored_true_positives = tp
    preserved_english_instances = len(already_correct)
    precision = tp / (tp + fp) if tp + fp else None
    recall = (
        (restored_true_positives + preserved_english_instances) / len(expected_indices)
        if expected_indices
        else None
    )
    denominator = restored_true_positives + false_negatives
    restoration_recall = restored_true_positives / denominator if denominator else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0
        else None
    )
    type_precision = (
        len(restored_types) / len(restored_types | false_types)
        if restored_types or false_types
        else None
    )
    type_recall = len(restored_types & target_types) / len(target_types) if target_types else None
    expected_count = len(expected_indices)
    preserved_after = len(already_correct | covered_targets)

    return {
        "expected_english_instances": expected_count,
        "expected_english_types": len(expected_types),
        "already_correct_latin_instances": preserved_english_instances,
        "already_correct_latin_types": len(already_correct_types),
        "restoration_targets": len(target_indices),
        "restored_true_positives": restored_true_positives,
        "preserved_english_instances": preserved_english_instances,
        "false_negatives": false_negatives,
        "tp": tp,
        "fp": fp,
        "fn": false_negatives,
        "precision": precision,
        "recall": recall,
        "restoration_recall": restoration_recall,
        "f1": f1,
        "type_level": {
            "expected_types": len(expected_types),
            "target_types": len(target_types),
            "restored_types": len(restored_types & target_types),
            "missed_types": len(missed_types),
            "false_types": len(false_types),
            "precision": type_precision,
            "recall": type_recall,
        },
        "restored_types": sorted(restored_types),
        "expected_types": sorted(expected_types),
        "target_types": sorted(target_types),
        "missed_types": sorted(missed_types),
        "false_types": sorted(false_types),
        "english_preservation": {
            "before_instances": preserved_english_instances,
            "after_instances": preserved_after,
            "before_rate": (preserved_english_instances / expected_count)
            if expected_count
            else None,
            "after_rate": (preserved_after / expected_count) if expected_count else None,
        },
        "telugu_only_false_substitutions": telugu_only_false_substitutions,
        "unmapped_decision_count": unmapped_decision_count,
        "corrections_applied": len(edits),
    }


def _union_type_set(records: Sequence[Mapping[str, Any]], key: str) -> set[str]:
    union: set[str] = set()
    for record in records:
        values = record.get(key, ())
        if not isinstance(values, (list, tuple, set, frozenset)):
            raise BilingualError(f"type set {key!r} must be a sequence of strings")
        union.update(str(value) for value in values)
    return union


def aggregate_restoration_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Micro-average instance counts and union type sets across utterances.

    Type counts are never summed across utterances. Per-record type lists are
    combined with global set unions so a type restored in one utterance is not
    double counted when it repeats elsewhere.
    """
    tp = sum(int(record["tp"]) for record in records)
    fp = sum(int(record["fp"]) for record in records)
    fn = sum(int(record["fn"]) for record in records)
    expected = sum(int(record["expected_english_instances"]) for record in records)
    already_correct = sum(int(record["preserved_english_instances"]) for record in records)
    targets = sum(int(record["restoration_targets"]) for record in records)
    telugu_only = sum(int(record["telugu_only_false_substitutions"]) for record in records)
    unmapped = sum(int(record["unmapped_decision_count"]) for record in records)
    precision = tp / (tp + fp) if tp + fp else None
    recall = (tp + already_correct) / expected if expected else None
    restoration_recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0
        else None
    )
    before_instances = sum(
        int(record["english_preservation"]["before_instances"]) for record in records
    )
    after_instances = sum(
        int(record["english_preservation"]["after_instances"]) for record in records
    )

    restored_types = _union_type_set(records, "restored_types")
    expected_types = _union_type_set(records, "expected_types")
    target_types = _union_type_set(records, "target_types")
    false_types = _union_type_set(records, "false_types")
    missed_types = target_types - restored_types
    type_precision = (
        len(restored_types) / len(restored_types | false_types)
        if restored_types or false_types
        else None
    )
    type_recall = len(restored_types) / len(target_types) if target_types else None
    return {
        "utterances": len(records),
        "expected_english_instances": expected,
        "already_correct_latin_instances": already_correct,
        "restoration_targets": targets,
        "restored_true_positives": tp,
        "preserved_english_instances": already_correct,
        "false_negatives": fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "restoration_recall": restoration_recall,
        "f1": f1,
        "type_level": {
            "expected_types": len(expected_types),
            "target_types": len(target_types),
            "restored_types": len(restored_types),
            "missed_types": len(missed_types),
            "false_types": len(false_types),
            "precision": type_precision,
            "recall": type_recall,
        },
        "english_preservation": {
            "before_instances": before_instances,
            "after_instances": after_instances,
            "before_rate": (before_instances / expected) if expected else None,
            "after_rate": (after_instances / expected) if expected else None,
        },
        "telugu_only_false_substitutions": telugu_only,
        "unmapped_decision_count": unmapped,
        "corrections_applied": sum(int(record["corrections_applied"]) for record in records),
    }
