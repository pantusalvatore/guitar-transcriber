import os
from typing import List

_AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac")


def list_audio_files(directory: str, extensions: tuple = _AUDIO_EXTENSIONS) -> List[str]:
    """List all audio files in directory, sorted by name."""
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Directory not found: {directory}")
    return [
        os.path.join(directory, f)
        for f in sorted(os.listdir(directory))
        if f.lower().endswith(extensions)
    ]
