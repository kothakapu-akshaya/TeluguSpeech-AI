"""Synthetic tests for script-aware hybrid reconciliation.

No torch, transformers, PEFT, model weights or audio files are loaded. The
fake backends return fixed strings and record calls.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from teluguspeech.asr.base import TIMING_METHOD_E2E, ASRError, TranscriptionResult
from teluguspeech.asr.hybrid import (
    HybridBackend,
    ReconciliationConfig,
    reconcile_hypotheses,
    script_profile,
    should_escalate,
)

PURE_TELUGU = "నేను ఇంటికి వెళ్తున్నాను"
MIXED = "నేను home కి వెళ్తున్నాను"
ENGLISH_ONLY = "I am going home"


class FakeBackend:
    family = "whisper"
    timing_method = TIMING_METHOD_E2E

    def __init__(self, text: str, *, sample_rate: int = 16_000, inference_s: float = 0.5):
        self._text = text
        self._sample_rate = sample_rate
        self._inference_s = inference_s
        self.model_cfg = SimpleNamespace(model_id="fake/model", revision="deadbeef")
        self.inference_cfg = SimpleNamespace(language="te", task="transcribe")
        self.backend_cfg = SimpleNamespace(family="whisper", settings={})
        self.processor_load_s = 0.1
        self.model_load_s = 0.2
        self.calls = 0
        self.closed = False

    @property
    def input_window_s(self) -> float:
        return 30.0

    @property
    def required_sample_rate(self) -> int:
        return self._sample_rate

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> TranscriptionResult:
        assert sample_rate == self._sample_rate
        self.calls += 1
        return TranscriptionResult(
            hypothesis=self._text,
            inference_s=self._inference_s,
            audio_duration_s=samples.size / float(sample_rate),
            diagnostics={"backend_text": self._text},
        )

    def metadata(self) -> dict:
        return {"family": self.family, "text": self._text}

    def diagnostics(self) -> dict:
        return {"family": self.family}

    def close(self) -> None:
        self.closed = True


def _samples() -> np.ndarray:
    return np.zeros(1600, dtype=np.float32)


def test_script_profile_classifies_tokens():
    profile = script_profile(MIXED)
    assert profile.has_telugu and profile.has_latin
    assert profile.is_mixed
    assert profile.telugu_tokens == 3
    assert profile.latin_tokens == 1
    assert profile.mixed_tokens == 0
    assert profile.telugu_ratio > 0.5


def test_script_profile_detects_intra_token_mixing():
    profile = script_profile("officeకి")
    assert profile.mixed_tokens == 1
    assert profile.telugu_tokens == 0
    assert profile.latin_tokens == 0


def test_reconcile_accepts_secondary_with_english_gain():
    result = reconcile_hypotheses(PURE_TELUGU, MIXED)
    assert result.selected == "secondary"
    assert result.hypothesis == MIXED
    assert result.reason == "english_gain_with_telugu_preserved"


def test_reconcile_rejects_secondary_without_english_gain():
    result = reconcile_hypotheses(PURE_TELUGU, "నేను ఇంటికి వెళ్తున్నా")
    assert result.selected == "primary"
    assert result.reason == "insufficient_english_gain"


def test_reconcile_rejects_telugu_script_loss():
    result = reconcile_hypotheses(PURE_TELUGU, ENGLISH_ONLY)
    assert result.selected == "primary"
    assert result.reason in {"telugu_token_loss", "telugu_script_lost"}


def test_reconcile_rejects_replacement_characters():
    result = reconcile_hypotheses(PURE_TELUGU, "నేను home \ufffd కి వెళ్తున్నాను")
    assert result.selected == "primary"
    assert result.reason == "secondary_replacement_chars"


def test_reconcile_rejects_secondary_ratio_collapse():
    config = ReconciliationConfig(min_secondary_telugu_ratio=0.95)
    result = reconcile_hypotheses(PURE_TELUGU, MIXED, config)
    assert result.selected == "primary"
    assert result.reason == "secondary_script_collapse"


def test_reconcile_handles_empty_hypotheses():
    assert reconcile_hypotheses(PURE_TELUGU, "   ").reason == "secondary_empty"
    assert reconcile_hypotheses("", MIXED).selected == "secondary"
    assert reconcile_hypotheses("", MIXED).reason == "primary_empty"


def test_reconcile_rejects_repetition_loop():
    looped = "నేను home home home home home కి వెళ్తున్నాను"
    result = reconcile_hypotheses(PURE_TELUGU, looped)
    assert result.selected == "primary"
    assert result.reason == "secondary_repetition_loop"


def test_reconcile_accepts_native_loanword_replacement():
    # Regression guard: replacing a Telugu-script English loanword with the
    # Latin word removes one Telugu token but must still be accepted.
    primary = "నేను ఆఫీస్ కి వెళ్తున్నాను"
    secondary = "నేను office కి వెళ్తున్నాను"
    result = reconcile_hypotheses(primary, secondary)
    assert result.selected == "secondary"
    assert result.reason == "english_gain_with_telugu_preserved"


def test_reconcile_rejects_unjustified_telugu_token_loss():
    # Two Telugu tokens vanish but only one Latin token is gained.
    primary = "నేను ఆఫీస్ కి వెళ్తున్నాను ఈ రోజు"
    secondary = "నేను office కి ఈ"
    result = reconcile_hypotheses(primary, secondary)
    assert result.selected == "primary"
    assert result.reason in {"telugu_token_loss", "telugu_char_loss"}


def test_reconcile_short_output_is_not_a_loop():
    result = reconcile_hypotheses("నేను ఇంటికి", "home home")
    assert result.reason != "secondary_repetition_loop"


def test_reconcile_rejects_length_explosion():
    long_secondary = " ".join([MIXED] * 4)
    result = reconcile_hypotheses(PURE_TELUGU, long_secondary)
    assert result.selected == "primary"
    assert result.reason == "secondary_too_long"


def test_reconcile_rejects_telugu_character_loss():
    # Token count is preserved but the Telugu span is gutted (truncation-like).
    primary = "నేను ఇంటికి వెళ్తున్నాను ఈ రోజు సాయంత్రం వస్తాను"
    secondary = "నే ఇం వె ఈ రో ళ సా వ home"
    result = reconcile_hypotheses(primary, secondary)
    assert result.selected == "primary"
    assert result.reason == "telugu_char_loss"


def test_reconcile_allows_native_word_substitution():
    # Replacing a native-script loanword with Latin must still be accepted.
    result = reconcile_hypotheses(PURE_TELUGU, MIXED)
    assert result.selected == "secondary"
    assert result.reason == "english_gain_with_telugu_preserved"


def test_reconcile_config_validates_new_bounds():
    with pytest.raises(ValueError, match="max_length_ratio"):
        ReconciliationConfig(max_length_ratio=0.5)
    with pytest.raises(ValueError, match="max_dominant_token_ratio"):
        ReconciliationConfig(max_dominant_token_ratio=1.5)
    with pytest.raises(ValueError, match="min_telugu_char_retention"):
        ReconciliationConfig(min_telugu_char_retention=-0.1)


def test_reconcile_config_records_guard_values():
    recorded = ReconciliationConfig().to_dict()
    assert recorded["max_length_ratio"] == 2.0
    assert recorded["max_dominant_token_ratio"] == 0.5
    assert recorded["min_telugu_char_retention"] == 0.75


def test_escalation_policies():
    pure = script_profile(PURE_TELUGU)
    mixed = script_profile(MIXED)
    assert should_escalate("never", pure) is False
    assert should_escalate("always", mixed) is True
    assert should_escalate("on_zero_latin", pure) is True
    assert should_escalate("on_zero_latin", mixed) is False
    with pytest.raises(ValueError, match="unknown escalation policy"):
        should_escalate("sometimes", pure)


def test_hybrid_never_policy_does_not_build_secondary():
    primary = FakeBackend(PURE_TELUGU)
    built: list[FakeBackend] = []

    def factory() -> FakeBackend:
        backend = FakeBackend(MIXED)
        built.append(backend)
        return backend

    backend = HybridBackend(primary, factory)
    result = backend.transcribe(_samples(), 16_000)
    assert built == []
    assert result.hypothesis == PURE_TELUGU
    assert result.diagnostics["hybrid"]["escalated"] is False
    assert primary.calls == 1


def test_hybrid_escalates_when_primary_has_no_latin():
    primary = FakeBackend(PURE_TELUGU)
    secondary = FakeBackend(MIXED, inference_s=0.25)
    backend = HybridBackend(primary, lambda: secondary, policy="on_zero_latin")
    result = backend.transcribe(_samples(), 16_000)
    assert secondary.calls == 1
    assert result.hypothesis == MIXED
    assert result.inference_s == pytest.approx(0.75)
    trace = result.diagnostics["hybrid"]
    assert trace["escalated"] is True
    assert trace["selected"] == "secondary"
    assert trace["secondary_diagnostics"] == {"backend_text": MIXED}


def test_hybrid_does_not_escalate_when_primary_already_has_latin():
    primary = FakeBackend(MIXED)
    secondary = FakeBackend(MIXED)
    backend = HybridBackend(primary, lambda: secondary, policy="on_zero_latin")
    backend.transcribe(_samples(), 16_000)
    assert secondary.calls == 0


def test_hybrid_always_policy_can_still_reject_secondary():
    primary = FakeBackend(MIXED)
    secondary = FakeBackend(MIXED)
    backend = HybridBackend(primary, lambda: secondary, policy="always")
    result = backend.transcribe(_samples(), 16_000)
    assert secondary.calls == 1
    assert result.diagnostics["hybrid"]["selected"] == "primary"
    assert result.diagnostics["hybrid"]["reason"] == "insufficient_english_gain"


def test_hybrid_builds_secondary_once():
    primary = FakeBackend(PURE_TELUGU)
    built: list[FakeBackend] = []

    def factory() -> FakeBackend:
        backend = FakeBackend(MIXED)
        built.append(backend)
        return backend

    backend = HybridBackend(primary, factory, policy="on_zero_latin")
    backend.transcribe(_samples(), 16_000)
    backend.transcribe(_samples(), 16_000)
    assert len(built) == 1
    assert built[0].calls == 2


def test_hybrid_rejects_sample_rate_mismatch_and_closes_secondary():
    primary = FakeBackend(PURE_TELUGU, sample_rate=16_000)
    secondary = FakeBackend(MIXED, sample_rate=8_000)
    backend = HybridBackend(primary, lambda: secondary, policy="on_zero_latin")
    with pytest.raises(ASRError, match="sample rate"):
        backend.transcribe(_samples(), 16_000)
    assert secondary.closed is True


def test_hybrid_close_closes_both_backends():
    primary = FakeBackend(PURE_TELUGU)
    secondary = FakeBackend(MIXED)
    backend = HybridBackend(primary, lambda: secondary, policy="always")
    backend.transcribe(_samples(), 16_000)
    backend.close()
    assert primary.closed is True
    assert secondary.closed is True
    backend.close()
    assert primary.closed is True


def test_hybrid_metadata_reports_policy_and_reconciliation():
    primary = FakeBackend(PURE_TELUGU)
    backend = HybridBackend(primary, lambda: FakeBackend(MIXED))
    metadata = backend.metadata()
    assert metadata["family"] == "whisper"
    assert metadata["hybrid"]["policy"] == "never"
    assert metadata["hybrid"]["secondary_loaded"] is False
    assert metadata["hybrid"]["reconciliation"]["min_english_gain"] == 1


def test_hybrid_reports_escalation_rate():
    primary = FakeBackend(PURE_TELUGU)
    backend = HybridBackend(primary, lambda: FakeBackend(MIXED), policy="on_zero_latin")
    for _ in range(4):
        backend.transcribe(_samples(), 16_000)
    counters = backend.metadata()["hybrid"]["counters"]
    assert counters["utterances"] == 4
    assert counters["escalations"] == 4
    assert counters["escalation_rate"] == 1.0


def test_hybrid_zero_escalation_rate_when_policy_never():
    primary = FakeBackend(PURE_TELUGU)
    backend = HybridBackend(primary, lambda: FakeBackend(MIXED))
    backend.transcribe(_samples(), 16_000)
    counters = backend.metadata()["hybrid"]["counters"]
    assert counters["escalations"] == 0
    assert counters["escalation_rate"] == 0.0
