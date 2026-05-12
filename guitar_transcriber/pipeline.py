import logging
import os
from dataclasses import dataclass
from typing import List, Optional

from guitar_transcriber.audio import load_audio
from guitar_transcriber.midi import note_events_to_midi
from guitar_transcriber.notation import note_events_to_score, score_to_musicxml, score_to_pdf
from models.registry import get_model

_logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    midi_path: Optional[str] = None
    musicxml_path: Optional[str] = None
    pdf_path: Optional[str] = None


def transcribe(
    audio_path: str,
    output_dir: str,
    formats: Optional[List[str]] = None,
    model: str = "basic_pitch",
) -> TranscriptionResult:
    """Transcribe audio file to requested output formats."""
    if formats is None:
        formats = ["midi", "musicxml"]

    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(audio_path))[0]

    audio, sr = load_audio(audio_path)
    events = get_model(model).predict(audio, sr)

    if not events:
        _logger.warning("No notes detected in %s", audio_path)

    result = TranscriptionResult()

    if "midi" in formats:
        path = os.path.join(output_dir, f"{stem}.mid")
        note_events_to_midi(events, path)
        result.midi_path = path

    if "musicxml" in formats or "pdf" in formats:
        score = note_events_to_score(events)
        if "musicxml" in formats:
            path = os.path.join(output_dir, f"{stem}.musicxml")
            score_to_musicxml(score, path)
            result.musicxml_path = path
        if "pdf" in formats:
            path = os.path.join(output_dir, f"{stem}.pdf")
            result.pdf_path = score_to_pdf(score, path)

    return result
