from abc import ABC, abstractmethod
from typing import List
import numpy as np

NoteEvent = tuple[int, float, float, int]  # (pitch_midi, onset_s, offset_s, velocity)


class ModelBase(ABC):
    @abstractmethod
    def predict(self, audio: np.ndarray, sr: int) -> List[NoteEvent]:
        """Run inference. Returns list of (pitch_midi, onset_s, offset_s, velocity)."""
        ...
