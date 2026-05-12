import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def synthetic_wav(tmp_path):
    """440 Hz sine wave, 1 second, 22050 Hz, mono float32."""
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False)
    audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    path = tmp_path / "test_440hz.wav"
    sf.write(str(path), audio, sr)
    return str(path)


@pytest.fixture
def note_events():
    """A4 (MIDI 69) for 0.5 seconds at velocity 80."""
    return [(69, 0.0, 0.5, 80)]
