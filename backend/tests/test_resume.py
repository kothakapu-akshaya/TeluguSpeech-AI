"""Resume-identity checks (regression coverage for nested run_meta schema)."""

from __future__ import annotations

import pytest

from teluguspeech.predict import PredictError, check_resume_meta

FINGERPRINT = "a" * 64
MANIFEST_SHA = "b" * 64


def meta(**overrides):
    value = {
        "config_fingerprint": FINGERPRINT,
        "manifest": {"sha256": MANIFEST_SHA},
    }
    value.update(overrides)
    return value


def test_resume_meta_accepts_matching_identity():
    check_resume_meta(meta(), FINGERPRINT, MANIFEST_SHA)


def test_resume_meta_rejects_changed_config():
    with pytest.raises(PredictError, match="configuration differs"):
        check_resume_meta(meta(), "c" * 64, MANIFEST_SHA)


def test_resume_meta_rejects_changed_manifest():
    with pytest.raises(PredictError, match="manifest differs"):
        check_resume_meta(meta(), FINGERPRINT, "d" * 64)


def test_resume_meta_rejects_top_level_manifest_sha():
    # The schema stores the hash under run_meta["manifest"]["sha256"].
    with pytest.raises(PredictError, match="manifest differs"):
        check_resume_meta(
            {"config_fingerprint": FINGERPRINT, "manifest_sha256": MANIFEST_SHA},
            FINGERPRINT,
            MANIFEST_SHA,
        )
