"""Explicit, testable text normalization for Telugu ASR evaluation.

Design rules
------------
* Originals are never mutated. Callers keep ``reference_original`` and
  ``hypothesis_original`` and evaluate on the normalized copies.
* Normalization does not translate, transliterate, or map digits.
* Latin letters are preserved (lower-cased) so that English-script output can
  be measured rather than silently erased.
* Punctuation and zero-width joiners are removed because FLEURS references
  and Whisper hypotheses differ in comma/space conventions around Telugu
  clitics and English tokens.
"""

from __future__ import annotations

import unicodedata

from teluguspeech.config import NormalizationConfig

ZERO_WIDTH_CHARS = frozenset("\u200b\u200c\u200d\u2060\ufeff")


def normalize_text(text: str, cfg: NormalizationConfig | None = None) -> str:
    """Return the normalized evaluation form of ``text``.

    The steps are applied in a fixed order: Unicode form -> zero-width removal
    -> punctuation removal -> ASCII lower-casing -> whitespace handling.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    cfg = cfg or NormalizationConfig()

    normalized = unicodedata.normalize(cfg.unicode_form, text)

    if cfg.remove_zero_width:
        normalized = "".join(ch for ch in normalized if ch not in ZERO_WIDTH_CHARS)

    if cfg.strip_punctuation:
        normalized = "".join(
            ch for ch in normalized if not unicodedata.category(ch).startswith("P")
        )

    if cfg.lowercase_latin:
        normalized = "".join(ch.lower() if ch.isascii() else ch for ch in normalized)

    normalized = (
        " ".join(normalized.split()) if cfg.collapse_whitespace else normalized.strip()
    )

    return normalized


def word_tokens(normalized_text: str) -> list[str]:
    """Whitespace word tokens used by WER."""
    return normalized_text.split()


def char_tokens(normalized_text: str, keep_spaces: bool = False) -> list[str]:
    """Character tokens used by CER.

    By default whitespace is excluded, which is the usual convention for
    Indic-script CER where word spacing is inconsistent between systems.
    """
    if keep_spaces:
        return list(normalized_text)
    return [ch for ch in normalized_text if not ch.isspace()]


def normalize_pair(
    reference: str,
    hypothesis: str,
    cfg: NormalizationConfig | None = None,
) -> dict[str, str]:
    """Normalize a reference/hypothesis pair while preserving both originals."""
    if not isinstance(reference, str) or not isinstance(hypothesis, str):
        raise TypeError("reference and hypothesis must both be strings")
    return {
        "reference_original": reference,
        "hypothesis_original": hypothesis,
        "reference_normalized": normalize_text(reference, cfg),
        "hypothesis_normalized": normalize_text(hypothesis, cfg),
    }
