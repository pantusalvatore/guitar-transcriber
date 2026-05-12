import logging
import warnings
from typing import List, Optional

from music21 import note, stream, tempo

NoteEvent = tuple[int, float, float, int]  # (pitch_midi, onset_s, offset_s, velocity)

_BPM = 120.0
_logger = logging.getLogger(__name__)


def note_events_to_score(events: List[NoteEvent]) -> stream.Score:
    """Convert note events to a music21 Score at 120 BPM."""
    score = stream.Score()
    part = stream.Part()
    part.append(tempo.MetronomeMark(number=_BPM))
    for pitch_midi, onset, offset, _velocity in events:
        duration_s = max(offset - onset, 0.05)
        duration_quarters = duration_s * (_BPM / 60.0)
        n = note.Note(int(pitch_midi))
        n.duration.quarterLength = round(duration_quarters, 4)
        part.append(n)
    score.append(part)
    return score


def score_to_musicxml(score: stream.Score, output_path: str) -> str:
    """Write score to MusicXML. Returns output_path."""
    score.write("musicxml", fp=output_path)
    return output_path


def score_to_pdf(score: stream.Score, output_path: str) -> Optional[str]:
    """Write score to PDF via LilyPond. Returns None if LilyPond unavailable."""
    try:
        result = score.write("lily.pdf", fp=output_path)
        return str(result)
    except Exception as exc:
        warnings.warn(f"PDF generation skipped (LilyPond not available): {exc}")
        return None
