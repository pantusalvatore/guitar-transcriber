import os
import warnings
import pytest
from music21 import stream
from guitar_transcriber.notation import note_events_to_score, score_to_musicxml, score_to_pdf


def test_returns_score(note_events):
    score = note_events_to_score(note_events)
    assert isinstance(score, stream.Score)


def test_score_has_one_note(note_events):
    score = note_events_to_score(note_events)
    assert len(list(score.flat.notes)) == 1


def test_score_correct_pitch(note_events):
    score = note_events_to_score(note_events)
    n = list(score.flat.notes)[0]
    assert n.pitch.midi == 69


def test_empty_events_produces_empty_score():
    score = note_events_to_score([])
    assert len(list(score.flat.notes)) == 0


def test_writes_musicxml(note_events, tmp_path):
    score = note_events_to_score(note_events)
    out = str(tmp_path / "out.xml")
    result = score_to_musicxml(score, out)
    assert os.path.exists(result)
    assert result == out


def test_score_to_pdf_returns_none_without_lilypond(note_events, tmp_path):
    score = note_events_to_score(note_events)
    out = str(tmp_path / "out.pdf")
    with warnings.catch_warnings(record=True):
        result = score_to_pdf(score, out)
    # Returns None if LilyPond not installed — no exception raised
    assert result is None or os.path.exists(result)
