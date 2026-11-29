"""Audio loading and conversion tests using generated temporary WAV files."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from teluguspeech.audio import AudioError, load_audio, resample_linear


def _write(path, samples, sample_rate, subtype="FLOAT"):
    sf.write(str(path), samples, sample_rate, subtype=subtype)
    return path


def test_loads_16k_mono_without_resampling(tmp_path):
    samples = 0.5 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000).astype(np.float32)
    path = _write(tmp_path / "a.wav", samples, 16000)
    audio = load_audio(path, target_sr=16000)
    assert audio.sample_rate == 16000
    assert audio.original_sample_rate == 16000
    assert audio.original_channels == 1
    assert audio.resampled is False
    assert audio.samples.dtype == np.float32
    assert audio.samples.shape == (16000,)
    assert audio.duration_s == pytest.approx(1.0, abs=1e-6)


def test_stereo_is_downmixed_by_averaging(tmp_path):
    left = np.full(1600, 0.2, dtype=np.float32)
    right = np.full(1600, 0.6, dtype=np.float32)
    path = _write(tmp_path / "stereo.wav", np.stack([left, right], axis=1), 16000)
    audio = load_audio(path)
    assert audio.original_channels == 2
    assert audio.samples.shape == (1600,)
    assert np.allclose(audio.samples, 0.4, atol=1e-6)


def test_8k_is_resampled_to_16k(tmp_path):
    samples = np.zeros(8000, dtype=np.float32)
    samples[4000] = 1.0
    path = _write(tmp_path / "low.wav", samples, 8000)
    audio = load_audio(path, target_sr=16000)
    assert audio.original_sample_rate == 8000
    assert audio.resampled is True
    assert audio.sample_rate == 16000
    assert audio.samples.shape[0] == pytest.approx(16000, abs=1)
    assert audio.duration_s == pytest.approx(1.0, abs=1e-6)


def test_missing_file_raises(tmp_path):
    with pytest.raises(AudioError, match="not found"):
        load_audio(tmp_path / "missing.wav")


def test_invalid_bytes_raise(tmp_path):
    path = tmp_path / "broken.wav"
    path.write_bytes(b"this is not audio")
    with pytest.raises(AudioError):
        load_audio(path)


def test_zero_length_audio_raises(tmp_path):
    path = tmp_path / "empty.wav"
    try:
        sf.write(str(path), np.zeros(0, dtype=np.float32), 16000)
    except Exception:
        path.write_bytes(b"")
    with pytest.raises(AudioError):
        load_audio(path)


def test_non_finite_samples_raise(tmp_path):
    samples = np.zeros(160, dtype=np.float32)
    samples[10] = np.nan
    path = _write(tmp_path / "nan.wav", samples, 16000)
    with pytest.raises(AudioError, match="non-finite"):
        load_audio(path)


def test_resample_linear_rejects_bad_input():
    with pytest.raises(AudioError):
        resample_linear(np.zeros(10, dtype=np.float32), 0, 16000)
    with pytest.raises(AudioError):
        resample_linear(np.zeros((2, 10), dtype=np.float32), 8000, 16000)
    with pytest.raises(AudioError):
        resample_linear(np.zeros(0, dtype=np.float32), 8000, 16000)


def test_resample_linear_preserves_constant_signal():
    out = resample_linear(np.full(100, 0.25, dtype=np.float32), 8000, 16000)
    assert out.shape == (200,)
    assert np.allclose(out, 0.25, atol=1e-6)
