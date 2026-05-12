from typing import List
import pretty_midi

NoteEvent = tuple[int, float, float, int]  # (pitch_midi, onset_s, offset_s, velocity)

_GUITAR_PROGRAM = 25  # Acoustic Guitar (steel) in General MIDI


def note_events_to_midi(events: List[NoteEvent], output_path: str) -> str:
    """Write note events to a MIDI file. Returns output_path."""
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=_GUITAR_PROGRAM)
    for pitch, onset, offset, velocity in events:
        note = pretty_midi.Note(
            velocity=max(1, min(127, velocity)),
            pitch=int(pitch),
            start=float(onset),
            end=float(max(offset, onset + 0.05)),
        )
        instrument.notes.append(note)
    midi.instruments.append(instrument)
    midi.write(output_path)
    return output_path
