import os
import numpy as np
import librosa

TARGET_SR = 22050
SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac"}


def load_audio(path: str) -> tuple[np.ndarray, int]:
    """Load audio file, resample to TARGET_SR, return mono float32 array."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Audio file not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    audio, _ = librosa.load(path, sr=TARGET_SR, mono=True)
    return audio.astype(np.float32), TARGET_SR
