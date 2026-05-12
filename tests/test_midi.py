import os
import pretty_midi
import pytest
from guitar_transcriber.midi import note_events_to_midi


def test_writes_file(note_events, tmp_path):
    out = str(tmp_path / "out.mid")
    result = note_events_to_midi(note_events, out)
    assert os.path.exists(result)


def test_returns_output_path(note_events, tmp_path):
    out = str(tmp_path / "out.mid")
    result = note_events_to_midi(note_events, out)
    assert result == out


def test_round_trip_pitch(note_events, tmp_path):
    out = str(tmp_path / "out.mid")
    note_events_to_midi(note_events, out)
    pm = pretty_midi.PrettyMIDI(out)
    pitches = [n.pitch for n in pm.instruments[0].notes]
    assert 69 in pitches


def test_round_trip_timing(note_events, tmp_path):
    out = str(tmp_path / "out.mid")
    note_events_to_midi(note_events, out)
    pm = pretty_midi.PrettyMIDI(out)
    n = pm.instruments[0].notes[0]
    assert abs(n.start - 0.0) < 0.01
    assert abs(n.end - 0.5) < 0.05


def test_empty_events_creates_valid_file(tmp_path):
    out = str(tmp_path / "empty.mid")
    note_events_to_midi([], out)
    pm = pretty_midi.PrettyMIDI(out)
    total_notes = sum(len(inst.notes) for inst in pm.instruments)
    assert total_notes == 0


def test_velocity_clamped_to_valid_range(tmp_path):
    events = [(60, 0.0, 0.5, 200)]  # velocity 200 is out of MIDI range
    out = str(tmp_path / "clamped.mid")
    note_events_to_midi(events, out)
    pm = pretty_midi.PrettyMIDI(out)
    assert pm.instruments[0].notes[0].velocity <= 127
