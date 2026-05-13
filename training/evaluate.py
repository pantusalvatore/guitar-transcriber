from typing import List
import numpy as np
import mir_eval

NoteEvent = tuple[int, float, float, int]  # (pitch_midi, onset_s, offset_s, velocity)


def _to_mir_eval(events: List[NoteEvent]):
    if not events:
        return np.zeros((0, 2)), np.zeros(0)
    intervals = np.array([[onset, offset] for _, onset, offset, _ in events])
    pitches = np.array([440.0 * 2 ** ((p - 69) / 12.0) for p, _, _, _ in events])
    return intervals, pitches


def evaluate_notes(
    reference: List[NoteEvent],
    estimated: List[NoteEvent],
    onset_tolerance: float = 0.05,
) -> dict:
    """Return note-level precision, recall, F1 using mir_eval."""
    ref_iv, ref_hz = _to_mir_eval(reference)
    est_iv, est_hz = _to_mir_eval(estimated)

    if len(ref_iv) == 0 and len(est_iv) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    precision, recall, f1, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_iv, ref_hz, est_iv, est_hz, onset_tolerance=onset_tolerance
    )
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}
