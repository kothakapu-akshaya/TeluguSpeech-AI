"""Opt-in, script-aware reconciliation for Telugu–English code-switching.

This module is deliberately model-agnostic and cheap to import. It does not
load torch, transformers or any model weights. It provides:

* :func:`script_profile` — deterministic Telugu/Latin script statistics;
* :func:`reconcile_hypotheses` — conservative whole-hypothesis selection;
* :class:`HybridBackend` — a lazy, sequential wrapper around a primary Telugu
  backend and an optional secondary bilingual backend.

The production default remains the pinned Whisper Telugu path. A
``HybridBackend`` is constructed explicitly by a research runner, never by the
application, and its escalation policy defaults to ``"never"``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from teluguspeech.asr.base import (
    TIMING_METHOD_E2E,
    ASRBackend,
    ASRError,
    TranscriptionResult,
)

TELUGU_START = 0x0C00
TELUGU_END = 0x0C7F
REPLACEMENT_CHARACTER = "\ufffd"

ESCALATION_POLICIES = ("never", "always", "on_zero_latin")
LOOP_CHECK_MIN_TOKENS = 4


def _is_telugu(char: str) -> bool:
    return TELUGU_START <= ord(char) <= TELUGU_END


def _is_latin(char: str) -> bool:
    return char.isascii() and char.isalpha()


@dataclass(frozen=True)
class ScriptProfile:
    """Script statistics for one hypothesis."""

    telugu_chars: int = 0
    latin_chars: int = 0
    tokens: int = 0
    telugu_tokens: int = 0
    latin_tokens: int = 0
    mixed_tokens: int = 0
    replacement_chars: int = 0
    dominant_token_ratio: float = 0.0

    @property
    def has_telugu(self) -> bool:
        return self.telugu_chars > 0

    @property
    def has_latin(self) -> bool:
        return self.latin_chars > 0

    @property
    def is_mixed(self) -> bool:
        return self.has_telugu and self.has_latin

    @property
    def telugu_ratio(self) -> float:
        total = self.telugu_chars + self.latin_chars
        return self.telugu_chars / total if total else 0.0

    @property
    def latin_ratio(self) -> float:
        total = self.telugu_chars + self.latin_chars
        return self.latin_chars / total if total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "telugu_chars": self.telugu_chars,
            "latin_chars": self.latin_chars,
            "tokens": self.tokens,
            "telugu_tokens": self.telugu_tokens,
            "latin_tokens": self.latin_tokens,
            "mixed_tokens": self.mixed_tokens,
            "replacement_chars": self.replacement_chars,
            "telugu_ratio": round(self.telugu_ratio, 6),
            "latin_ratio": round(self.latin_ratio, 6),
            "dominant_token_ratio": round(self.dominant_token_ratio, 6),
            "is_mixed": self.is_mixed,
        }


def script_profile(text: str) -> ScriptProfile:
    """Count Telugu and Latin characters and classify whitespace tokens."""
    telugu_chars = latin_chars = replacement_chars = 0
    telugu_tokens = latin_tokens = mixed_tokens = 0
    tokens = text.split()
    for token in tokens:
        has_telugu = has_latin = False
        for char in token:
            if _is_telugu(char):
                telugu_chars += 1
                has_telugu = True
            elif _is_latin(char):
                latin_chars += 1
                has_latin = True
            elif char == REPLACEMENT_CHARACTER:
                replacement_chars += 1
        if has_telugu and has_latin:
            mixed_tokens += 1
        elif has_telugu:
            telugu_tokens += 1
        elif has_latin:
            latin_tokens += 1
    dominant = max(Counter(tokens).values()) / len(tokens) if tokens else 0.0
    return ScriptProfile(
        telugu_chars=telugu_chars,
        latin_chars=latin_chars,
        tokens=len(tokens),
        telugu_tokens=telugu_tokens,
        latin_tokens=latin_tokens,
        mixed_tokens=mixed_tokens,
        replacement_chars=replacement_chars,
        dominant_token_ratio=dominant,
    )


@dataclass(frozen=True)
class ReconciliationConfig:
    """Conservative acceptance rules for replacing the primary hypothesis."""

    min_english_gain: int = 1
    max_telugu_token_loss: float = 0.0
    min_secondary_telugu_ratio: float = 0.5
    reject_replacement_chars: bool = True
    max_length_ratio: float = 2.0
    max_dominant_token_ratio: float = 0.5
    min_telugu_char_retention: float = 0.75

    def __post_init__(self) -> None:
        if self.min_english_gain < 0:
            raise ValueError("min_english_gain must be non-negative")
        if not 0.0 <= self.max_telugu_token_loss <= 1.0:
            raise ValueError("max_telugu_token_loss must be within [0, 1]")
        if not 0.0 <= self.min_secondary_telugu_ratio <= 1.0:
            raise ValueError("min_secondary_telugu_ratio must be within [0, 1]")
        if self.max_length_ratio < 1.0:
            raise ValueError("max_length_ratio must be at least 1.0")
        if not 0.0 <= self.max_dominant_token_ratio <= 1.0:
            raise ValueError("max_dominant_token_ratio must be within [0, 1]")
        if not 0.0 <= self.min_telugu_char_retention <= 1.0:
            raise ValueError("min_telugu_char_retention must be within [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_english_gain": self.min_english_gain,
            "max_telugu_token_loss": self.max_telugu_token_loss,
            "min_secondary_telugu_ratio": self.min_secondary_telugu_ratio,
            "reject_replacement_chars": self.reject_replacement_chars,
            "max_length_ratio": self.max_length_ratio,
            "max_dominant_token_ratio": self.max_dominant_token_ratio,
            "min_telugu_char_retention": self.min_telugu_char_retention,
        }


@dataclass(frozen=True)
class ReconciliationResult:
    """Selected hypothesis plus the decision trace."""

    hypothesis: str
    selected: str
    reason: str
    primary: ScriptProfile
    secondary: ScriptProfile

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": self.selected,
            "reason": self.reason,
            "primary": self.primary.to_dict(),
            "secondary": self.secondary.to_dict(),
        }


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def reconcile_hypotheses(
    primary_text: str,
    secondary_text: str,
    config: ReconciliationConfig | None = None,
) -> ReconciliationResult:
    """Choose the primary or secondary whole hypothesis under strict rules.

    The secondary is accepted only when it adds English tokens, retains at
    least the primary's pure-Telugu token count (within the configured loss),
    keeps a sufficient Telugu character ratio, and does not contain the Unicode
    replacement character. No token-level merging is attempted: whole-hypothesis
    selection is auditable and cannot silently splice unrelated content.
    """
    cfg = config or ReconciliationConfig()
    primary = _normalize_whitespace(primary_text)
    secondary = _normalize_whitespace(secondary_text)
    primary_profile = script_profile(primary)
    secondary_profile = script_profile(secondary)

    def result(selected: str, reason: str) -> ReconciliationResult:
        return ReconciliationResult(
            hypothesis=primary if selected == "primary" else secondary,
            selected=selected,
            reason=reason,
            primary=primary_profile,
            secondary=secondary_profile,
        )

    if not secondary:
        return result("primary", "secondary_empty")
    if cfg.reject_replacement_chars and secondary_profile.replacement_chars:
        return result("primary", "secondary_replacement_chars")
    if (
        secondary_profile.tokens >= LOOP_CHECK_MIN_TOKENS
        and secondary_profile.dominant_token_ratio > cfg.max_dominant_token_ratio
    ):
        return result("primary", "secondary_repetition_loop")
    if not primary:
        return result("secondary", "primary_empty")
    if (
        primary_profile.tokens
        and secondary_profile.tokens > cfg.max_length_ratio * primary_profile.tokens
    ):
        return result("primary", "secondary_too_long")

    english_gain = secondary_profile.latin_tokens - primary_profile.latin_tokens
    if english_gain < cfg.min_english_gain:
        return result("primary", "insufficient_english_gain")

    if primary_profile.telugu_tokens:
        # A gained Latin token may legitimately replace one Telugu-script
        # token (a transliterated English loanword). Only losses beyond that
        # allowance count as unjustified Telugu loss.
        loss_count = primary_profile.telugu_tokens - secondary_profile.telugu_tokens
        unjustified = loss_count - max(0, english_gain)
        if unjustified > cfg.max_telugu_token_loss * primary_profile.telugu_tokens:
            return result("primary", "telugu_token_loss")
        if secondary_profile.telugu_tokens == 0:
            return result("primary", "telugu_script_lost")
        if (
            secondary_profile.telugu_ratio < cfg.min_secondary_telugu_ratio
            and primary_profile.telugu_ratio >= cfg.min_secondary_telugu_ratio
        ):
            return result("primary", "secondary_script_collapse")
        retained = secondary_profile.telugu_chars / primary_profile.telugu_chars
        if retained < cfg.min_telugu_char_retention:
            return result("primary", "telugu_char_loss")

    return result("secondary", "english_gain_with_telugu_preserved")


def should_escalate(policy: str, profile: ScriptProfile) -> bool:
    """Decide whether the secondary backend should run for this utterance."""
    if policy == "never":
        return False
    if policy == "always":
        return True
    if policy == "on_zero_latin":
        return profile.telugu_tokens > 0 and profile.latin_tokens == 0
    raise ValueError(f"unknown escalation policy: {policy!r}")


class HybridBackend:
    """Sequential primary/secondary backend with conservative reconciliation.

    The secondary backend is built lazily by ``secondary_factory`` and only on
    an escalation. This keeps the default path single-model and lets a caller
    avoid loading a second model unless the policy triggers. ``close()`` closes
    both backends.
    """

    family = "hybrid"
    timing_method = TIMING_METHOD_E2E

    def __init__(
        self,
        primary: ASRBackend,
        secondary_factory: Callable[[], ASRBackend],
        *,
        policy: str = "never",
        reconciliation: ReconciliationConfig | None = None,
    ) -> None:
        if policy not in ESCALATION_POLICIES:
            raise ValueError(f"policy must be one of {ESCALATION_POLICIES}, got {policy!r}")
        self.primary = primary
        self.secondary_factory = secondary_factory
        self.policy = policy
        self.reconciliation = reconciliation or ReconciliationConfig()
        self._secondary: ASRBackend | None = None
        self._closed = False
        self.utterances = 0
        self.escalations = 0

    @property
    def model_cfg(self) -> Any:
        return self.primary.model_cfg

    @property
    def inference_cfg(self) -> Any:
        return self.primary.inference_cfg

    @property
    def backend_cfg(self) -> Any:
        return self.primary.backend_cfg

    @property
    def processor_load_s(self) -> float:
        return self.primary.processor_load_s

    @property
    def model_load_s(self) -> float:
        return self.primary.model_load_s

    @property
    def input_window_s(self) -> float | None:
        return self.primary.input_window_s

    @property
    def required_sample_rate(self) -> int:
        return self.primary.required_sample_rate

    @property
    def secondary_loaded(self) -> bool:
        return self._secondary is not None

    def _ensure_secondary(self) -> ASRBackend:
        if self._secondary is None:
            secondary = self.secondary_factory()
            actual_rate = secondary.required_sample_rate
            if actual_rate != self.required_sample_rate:
                secondary.close()
                raise ASRError(
                    "secondary backend sample rate does not match the primary: "
                    f"{actual_rate} != {self.required_sample_rate}"
                )
            self._secondary = secondary
        return self._secondary

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> TranscriptionResult:
        primary_result = self.primary.transcribe(samples, sample_rate)
        profile = script_profile(primary_result.hypothesis)
        escalated = should_escalate(self.policy, profile)
        self.utterances += 1
        if escalated:
            self.escalations += 1
        if not escalated:
            return TranscriptionResult(
                hypothesis=primary_result.hypothesis,
                inference_s=primary_result.inference_s,
                audio_duration_s=primary_result.audio_duration_s,
                diagnostics={
                    **primary_result.diagnostics,
                    "hybrid": {
                        "policy": self.policy,
                        "escalated": False,
                        "selected": "primary",
                        "reason": "policy_not_triggered",
                        "primary": profile.to_dict(),
                        "secondary": None,
                        "config": self.reconciliation.to_dict(),
                    },
                },
            )

        secondary = self._ensure_secondary()
        secondary_result = secondary.transcribe(samples, sample_rate)
        reconciliation = reconcile_hypotheses(
            primary_result.hypothesis,
            secondary_result.hypothesis,
            self.reconciliation,
        )
        return TranscriptionResult(
            hypothesis=reconciliation.hypothesis,
            inference_s=primary_result.inference_s + secondary_result.inference_s,
            audio_duration_s=primary_result.audio_duration_s,
            diagnostics={
                **primary_result.diagnostics,
                "hybrid": {
                    "policy": self.policy,
                    "escalated": True,
                    "selected": reconciliation.selected,
                    "reason": reconciliation.reason,
                    "primary": reconciliation.primary.to_dict(),
                    "secondary": reconciliation.secondary.to_dict(),
                    "secondary_diagnostics": dict(secondary_result.diagnostics),
                    "config": self.reconciliation.to_dict(),
                },
            },
        )

    def metadata(self) -> dict[str, Any]:
        data = dict(self.primary.metadata())
        data["hybrid"] = {
            "policy": self.policy,
            "secondary_loaded": self.secondary_loaded,
            "reconciliation": self.reconciliation.to_dict(),
            "counters": self._counters(),
        }
        return data

    def _counters(self) -> dict[str, Any]:
        rate = self.escalations / self.utterances if self.utterances else 0.0
        return {
            "utterances": self.utterances,
            "escalations": self.escalations,
            "escalation_rate": round(rate, 6),
        }

    def diagnostics(self) -> dict[str, Any]:
        return {
            **self.primary.diagnostics(),
            "hybrid": {
                "policy": self.policy,
                "secondary_loaded": self.secondary_loaded,
                "reconciliation": self.reconciliation.to_dict(),
                "counters": self._counters(),
            },
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._secondary is not None:
            self._secondary.close()
            self._secondary = None
        self.primary.close()


__all__ = [
    "ESCALATION_POLICIES",
    "LOOP_CHECK_MIN_TOKENS",
    "HybridBackend",
    "ReconciliationConfig",
    "ReconciliationResult",
    "ScriptProfile",
    "reconcile_hypotheses",
    "script_profile",
    "should_escalate",
]
