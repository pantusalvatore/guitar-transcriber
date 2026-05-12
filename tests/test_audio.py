import numpy as np
import pytest
from guitar_transcriber.audio import load_audio, TARGET_SR, SUPPORTED_EXTENSIONS


def test_load_returns_mono(synthetic_wav):
    audio, sr = load_audio(synthetic_wav)
    assert audio.ndim == 1


def test_load_returns_target_sr(synthetic_wav):
    audio, sr = load_audio(synthetic_wav)
    assert sr == TARGET_SR


def test_load_returns_float32(synthetic_wav):
    audio, sr = load_audio(synthetic_wav)
    assert audio.dtype == np.float32


def test_load_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_audio("/nonexistent/does_not_exist.wav")


def test_load_unsupported_format(tmp_path):
    bad = tmp_path / "bad.xyz"
    bad.write_bytes(b"not audio")
    with pytest.raises(ValueError, match="Unsupported format"):
        load_audio(str(bad))


def test_supported_extensions_covers_wav_mp3_flac():
    assert ".wav" in SUPPORTED_EXTENSIONS
    assert ".mp3" in SUPPORTED_EXTENSIONS
    assert ".flac" in SUPPORTED_EXTENSIONS
