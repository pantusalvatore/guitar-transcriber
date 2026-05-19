"""
data/urmp_loader.py
-------------------
Loader for the University of Rochester Multi-Modal Music Performance (URMP) dataset.

Dataset: https://labsites.rochester.edu/air/projects/URMP.html

Directory structure expected:
    <root>/
        01_Jupiter_vn_vc/
            AuSep_1_vn_01_Jupiter.wav
            AuSep_2_vc_01_Jupiter.wav
            AuMix_01_Jupiter.wav
            Notes_1_vn_01_Jupiter.txt
            Notes_2_vc_01_Jupiter.txt
            Sco_01_Jupiter.mid
        ...

Each Notes_*.txt file has columns:
    onset_time  offset_time  midi_pitch
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import librosa
import pretty_midi


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class NoteAnnotation:
    """A single annotated note event."""
    onset: float        # seconds
    offset: float       # seconds
    midi_pitch: int     # MIDI pitch number (0-127)

    @property
    def duration(self) -> float:
        return max(0.0, self.offset - self.onset)


@dataclass
class InstrumentTrack:
    """Audio + annotations for a single instrument within a piece."""
    piece_id: str                          # e.g. "01_Jupiter"
    instrument_tag: str                    # e.g. "vn", "vc", "fl"
    track_index: int                       # 1-based index within the piece
    audio_path: Optional[Path] = None
    notes: list[NoteAnnotation] = field(default_factory=list)

    def load_audio(
        self,
        sr: int = 22050,
        mono: bool = True,
    ) -> tuple[np.ndarray, int]:
        """Load audio with librosa. Returns (y, sr)."""
        if self.audio_path is None or not self.audio_path.exists():
            raise FileNotFoundError(f"Audio not found: {self.audio_path}")
        y, sample_rate = librosa.load(str(self.audio_path), sr=sr, mono=mono)
        return y, sample_rate


@dataclass
class URMPPiece:
    """All tracks + mix for one URMP piece."""
    piece_id: str                           # e.g. "01_Jupiter"
    piece_dir: Path
    mix_audio_path: Optional[Path] = None
    tracks: list[InstrumentTrack] = field(default_factory=list)
    score_midi_path: Optional[Path] = None

    # ------------------------------------------------------------------ #
    # Audio helpers                                                        #
    # ------------------------------------------------------------------ #

    def load_mix(self, sr: int = 22050) -> tuple[np.ndarray, int]:
        """Load the full mix audio."""
        if self.mix_audio_path is None or not self.mix_audio_path.exists():
            raise FileNotFoundError(f"Mix audio not found: {self.mix_audio_path}")
        y, sample_rate = librosa.load(str(self.mix_audio_path), sr=sr, mono=True)
        return y, sample_rate

    # ------------------------------------------------------------------ #
    # MIDI helpers                                                         #
    # ------------------------------------------------------------------ #

    def load_score_midi(self) -> pretty_midi.PrettyMIDI:
        """Load the reference score as PrettyMIDI object."""
        if self.score_midi_path is None or not self.score_midi_path.exists():
            raise FileNotFoundError(f"Score MIDI not found: {self.score_midi_path}")
        return pretty_midi.PrettyMIDI(str(self.score_midi_path))

    def get_score_piano_roll(
        self,
        fs: int = 50,
        pitch_range: tuple[int, int] = (21, 109),
    ) -> np.ndarray:
        """
        Return the reference score as a binary piano-roll.

        Args:
            fs: frames per second (time resolution)
            pitch_range: (low, high) MIDI pitch bounds (inclusive)

        Returns:
            piano_roll: np.ndarray of shape (n_pitches, n_frames), binary {0, 1}
        """
        midi = self.load_score_midi()
        pr = midi.get_piano_roll(fs=fs)  # (128, T)
        low, high = pitch_range
        pr = (pr[low:high + 1] > 0).astype(np.float32)
        return pr

    # ------------------------------------------------------------------ #
    # Annotation helpers                                                   #
    # ------------------------------------------------------------------ #

    def all_notes(self) -> list[NoteAnnotation]:
        """Merge all instrument note annotations into a single sorted list."""
        merged = []
        for track in self.tracks:
            merged.extend(track.notes)
        merged.sort(key=lambda n: n.onset)
        return merged


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _parse_notes_file(path: Path) -> list[NoteAnnotation]:
    """Parse a Notes_*.txt annotation file."""
    notes = []
    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            onset, offset, pitch = float(parts[0]), float(parts[1]), float(parts[2])
            notes.append(NoteAnnotation(onset=onset, offset=offset, midi_pitch=int(round(pitch))))
    return notes


def _instrument_tag_from_filename(name: str) -> str:
    """
    Extract instrument tag from filenames like 'AuSep_1_vn_01_Jupiter.wav'
    or 'Notes_2_vc_01_Jupiter.txt'.
    """
    parts = name.split("_")
    if len(parts) >= 3:
        return parts[2]
    return "unknown"


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

class URMPDataset:
    """
    Loader for the URMP dataset.

    Usage::

        dataset = URMPDataset("/path/to/URMP/Dataset")
        pieces = dataset.load_all()
        for piece in pieces:
            y, sr = piece.load_mix()
            pr = piece.get_score_piano_roll(fs=50)
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"URMP root not found: {self.root}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def piece_dirs(self) -> list[Path]:
        """Return sorted list of piece subdirectories."""
        pattern = re.compile(r"^\d{2}_")
        dirs = sorted(
            d for d in self.root.iterdir()
            if d.is_dir() and pattern.match(d.name)
        )
        return dirs

    def load_piece(self, piece_dir: Path) -> URMPPiece:
        """Load a single URMP piece from its directory."""
        piece_id = piece_dir.name  # e.g. "01_Jupiter_vn_vc"
        piece = URMPPiece(piece_id=piece_id, piece_dir=piece_dir)

        # ---- score MIDI ------------------------------------------------
        midi_files = list(piece_dir.glob("Sco_*.mid"))
        if midi_files:
            piece.score_midi_path = midi_files[0]

        # ---- mix audio -------------------------------------------------
        mix_files = list(piece_dir.glob("AuMix_*.wav"))
        if mix_files:
            piece.mix_audio_path = mix_files[0]

        # ---- separated audio + annotations -----------------------------
        # Group by track index
        sep_files: dict[int, dict] = {}

        for wav_file in sorted(piece_dir.glob("AuSep_*.wav")):
            m = re.match(r"AuSep_(\d+)_(\w+)_", wav_file.name)
            if m:
                idx = int(m.group(1))
                tag = m.group(2)
                sep_files.setdefault(idx, {})["audio"] = wav_file
                sep_files.setdefault(idx, {})["tag"] = tag

        for txt_file in sorted(piece_dir.glob("Notes_*.txt")):
            m = re.match(r"Notes_(\d+)_", txt_file.name)
            if m:
                idx = int(m.group(1))
                sep_files.setdefault(idx, {})["notes_path"] = txt_file

        for idx, info in sorted(sep_files.items()):
            tag = info.get("tag", "unknown")
            audio = info.get("audio")
            notes_path = info.get("notes_path")
            notes = _parse_notes_file(notes_path) if notes_path else []
            track = InstrumentTrack(
                piece_id=piece_id,
                instrument_tag=tag,
                track_index=idx,
                audio_path=audio,
                notes=notes,
            )
            piece.tracks.append(track)

        return piece

    def load_all(self, max_pieces: int | None = None) -> list[URMPPiece]:
        """Load all (or up to max_pieces) pieces from the dataset."""
        pieces = []
        for i, d in enumerate(self.piece_dirs()):
            if max_pieces is not None and i >= max_pieces:
                break
            pieces.append(self.load_piece(d))
        return pieces

    def load_by_id(self, piece_id: str) -> URMPPiece:
        """Load a piece by its directory name (full or prefix match)."""
        for d in self.piece_dirs():
            if d.name == piece_id or d.name.startswith(piece_id):
                return self.load_piece(d)
        raise ValueError(f"Piece '{piece_id}' not found in {self.root}")

    def instrument_types(self) -> list[str]:
        """Return a sorted list of unique instrument tags across the dataset."""
        tags = set()
        for d in self.piece_dirs():
            for wav in d.glob("AuSep_*.wav"):
                m = re.match(r"AuSep_\d+_(\w+)_", wav.name)
                if m:
                    tags.add(m.group(1))
        return sorted(tags)


# ---------------------------------------------------------------------------
# Utility: notes → piano-roll
# ---------------------------------------------------------------------------

def notes_to_piano_roll(
    notes: list[NoteAnnotation],
    duration: float,
    fs: int = 50,
    pitch_range: tuple[int, int] = (21, 109),
) -> np.ndarray:
    """
    Convert a list of NoteAnnotation objects to a binary piano-roll.

    Args:
        notes: list of NoteAnnotation
        duration: total duration in seconds
        fs: frames per second
        pitch_range: (low, high) MIDI pitch bounds (inclusive)

    Returns:
        piano_roll: np.ndarray of shape (n_pitches, n_frames)
    """
    low, high = pitch_range
    n_pitches = high - low + 1
    n_frames = int(np.ceil(duration * fs))
    pr = np.zeros((n_pitches, n_frames), dtype=np.float32)

    for note in notes:
        pitch_idx = int(note.midi_pitch) - low
        if pitch_idx < 0 or pitch_idx >= n_pitches:
            continue
        onset_frame = int(note.onset * fs)
        offset_frame = min(int(note.offset * fs) + 1, n_frames)
        pr[pitch_idx, onset_frame:offset_frame] = 1.0

    return pr


if __name__ == "__main__":
    import sys

    root = sys.argv[1] if len(sys.argv) > 1 else "./URMP/Dataset"
    try:
        ds = URMPDataset(root)
        pieces = ds.load_all(max_pieces=3)
        for p in pieces:
            print(f"{p.piece_id}: {len(p.tracks)} tracks, MIDI={p.score_midi_path is not None}")
            for t in p.tracks:
                print(f"  [{t.track_index}] {t.instrument_tag}: {len(t.notes)} notes")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Usage: python urmp_loader.py /path/to/URMP/Dataset")