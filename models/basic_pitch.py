from typing import List
import numpy as np

from guitar_transcriber.exceptions import TranscriptionError
from models.base import ModelBase, NoteEvent


class BasicPitchModel(ModelBase):
    """Wraps Spotify Basic Pitch for guitar AMT."""

    def predict(self, audio: np.ndarray, sr: int) -> List[NoteEvent]:
        try:
            from basic_pitch.inference import predict
            from basic_pitch import ICASSP_2022_MODEL_PATH

            _, midi_data, _ = predict(audio, ICASSP_2022_MODEL_PATH)
            events: List[NoteEvent] = []
            for instrument in midi_data.instruments:
                for n in instrument.notes:
                    events.append((n.pitch, n.start, n.end, n.velocity))
            return events
        except Exception as exc:
            raise TranscriptionError(f"Basic Pitch inference failed: {exc}") from exc
