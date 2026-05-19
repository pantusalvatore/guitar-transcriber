"""
alignment/dtw_aligner.py
------------------------
DTW-based music score alignment.

Two aligners are provided:

1. **DTWAligner** — works directly on piano-roll features (binary or
   continuous). Good baseline when an AMT system already produces a
   piano-roll (e.g. the output of Basic Pitch or the CNN+Bi-LSTM model
   in this repo).

2. **ChromaDTWAligner** — converts audio and MIDI to 12-dimensional chroma
   vectors before aligning. More robust to timbral differences and transient
   noise; recommended when comparing raw audio against a MIDI reference.

Both classes return an **AlignmentResult** dataclass with the full warping
path and convenience methods for downstream evaluation.

References
----------
- Müller, M. (2007). *Information Retrieval for Music and Motion*. Springer.
- Ewert, S., Müller, M., & Kurth, F. (2009). High-resolution audio
  synchronization using chroma onset features. ICASSP.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import librosa
import pretty_midi
from scipy.spatial.distance import cdist


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class AlignmentResult:
    """
    Output of a DTW alignment run.

    Attributes
    ----------
    wp : np.ndarray, shape (L, 2)
        Warping path as array of (score_frame, perf_frame) index pairs.
    cost_matrix : np.ndarray, shape (N, M)
        Accumulated cost matrix (before traceback).
    fs : int
        Frame rate used during alignment (frames per second).
    score_duration : float
        Duration of the score (seconds).
    perf_duration : float
        Duration of the performance (seconds).
    method : str
        Identifier of the alignment method used.
    """

    wp: np.ndarray                          # (L, 2)  — score, perf frame pairs
    cost_matrix: np.ndarray                 # (N, M)
    fs: int
    score_duration: float
    perf_duration: float
    method: str = "dtw"
    extra: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    # Conversion helpers                                                   #
    # ------------------------------------------------------------------ #

    def score_to_perf_time(self, score_time: float) -> float:
        """Map a score time (s) to the estimated performance time (s)."""
        score_frame = int(score_time * self.fs)
        # Find closest warping path entry whose score index == score_frame
        idx = np.searchsorted(self.wp[:, 0], score_frame)
        idx = np.clip(idx, 0, len(self.wp) - 1)
        perf_frame = self.wp[idx, 1]
        return float(perf_frame) / self.fs

    def perf_to_score_time(self, perf_time: float) -> float:
        """Map a performance time (s) to the estimated score time (s)."""
        perf_frame = int(perf_time * self.fs)
        idx = np.searchsorted(self.wp[:, 1], perf_frame)
        idx = np.clip(idx, 0, len(self.wp) - 1)
        score_frame = self.wp[idx, 0]
        return float(score_frame) / self.fs

    def alignment_error_curve(
        self,
        gt_score_times: np.ndarray,
        gt_perf_times: np.ndarray,
    ) -> np.ndarray:
        """
        Compute per-event alignment error (absolute, seconds).

        Parameters
        ----------
        gt_score_times : (K,) ground-truth score onset times
        gt_perf_times  : (K,) corresponding performance onset times

        Returns
        -------
        errors : (K,) absolute alignment errors in seconds
        """
        estimated_perf = np.array(
            [self.score_to_perf_time(t) for t in gt_score_times]
        )
        return np.abs(estimated_perf - gt_perf_times)


# ---------------------------------------------------------------------------
# Core DTW routine (pure NumPy, avoids scipy dependency for full matrix)
# ---------------------------------------------------------------------------

def _dtw(
    X: np.ndarray,
    Y: np.ndarray,
    metric: str = "cosine",
    step_sizes: tuple[tuple[int, int], ...] = ((1, 0), (0, 1), (1, 1)),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Standard DTW between feature matrices X (N, D) and Y (M, D).

    Returns
    -------
    D_acc : (N, M) accumulated cost matrix
    wp    : (L, 2) warping path as (i, j) index pairs
    """
    # Pairwise cost matrix
    C = cdist(X, Y, metric=metric).astype(np.float64)

    N, M = C.shape
    D = np.full((N, M), np.inf)
    D[0, 0] = C[0, 0]

    # Forward pass
    for i in range(N):
        for j in range(M):
            if i == 0 and j == 0:
                continue
            candidates = []
            for di, dj in step_sizes:
                pi, pj = i - di, j - dj
                if pi >= 0 and pj >= 0:
                    candidates.append(D[pi, pj])
            D[i, j] = C[i, j] + min(candidates) if candidates else C[i, j]

    # Traceback
    path = []
    i, j = N - 1, M - 1
    path.append((i, j))
    while i > 0 or j > 0:
        best_prev = None
        best_cost = np.inf
        for di, dj in step_sizes:
            pi, pj = i - di, j - dj
            if pi >= 0 and pj >= 0 and D[pi, pj] < best_cost:
                best_cost = D[pi, pj]
                best_prev = (pi, pj)
        if best_prev is None:
            break
        i, j = best_prev
        path.append((i, j))

    path.reverse()
    return D, np.array(path, dtype=np.int32)


def _dtw_fast(
    X: np.ndarray,
    Y: np.ndarray,
    metric: str = "cosine",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Faster DTW using librosa's built-in implementation (scipy back-end).
    Returns (D_acc, wp) with wp shape (L, 2).
    """
    C = cdist(X, Y, metric=metric).astype(np.float64)
    D, wp = librosa.sequence.dtw(C=C, backtrack=True)
    # librosa returns wp as (L, 2) with rows = (query_idx, ref_idx)
    # We want (score_frame, perf_frame); convention depends on caller.
    return D, wp


# ---------------------------------------------------------------------------
# Piano-roll DTW Aligner
# ---------------------------------------------------------------------------

class DTWAligner:
    """
    Align an estimated piano-roll (from AMT) to a reference score piano-roll
    using standard DTW on binarized or continuous piano-roll features.

    Parameters
    ----------
    fs : int
        Frame rate in frames/second (must match the piano-roll resolution).
    metric : str
        Distance metric for frame comparison ('cosine', 'euclidean', 'cityblock').
    use_fast : bool
        If True, delegate to librosa's optimised DTW backend.
    """

    def __init__(
        self,
        fs: int = 50,
        metric: str = "cosine",
        use_fast: bool = True,
    ):
        self.fs = fs
        self.metric = metric
        self.use_fast = use_fast

    def align(
        self,
        score_pr: np.ndarray,
        perf_pr: np.ndarray,
    ) -> AlignmentResult:
        """
        Align two piano-rolls.

        Parameters
        ----------
        score_pr : (n_pitches, N)  reference score piano-roll
        perf_pr  : (n_pitches, M)  estimated performance piano-roll

        Returns
        -------
        AlignmentResult
        """
        # Transpose → (N, D) and (M, D) for cdist
        X = score_pr.T.astype(np.float64)   # (N, n_pitches)
        Y = perf_pr.T.astype(np.float64)    # (M, n_pitches)

        # Add small epsilon to avoid NaN in cosine distance for zero vectors
        X = X + 1e-9
        Y = Y + 1e-9

        if self.use_fast:
            D, wp = _dtw_fast(X, Y, metric=self.metric)
        else:
            D, wp = _dtw(X, Y, metric=self.metric)

        return AlignmentResult(
            wp=wp,
            cost_matrix=D,
            fs=self.fs,
            score_duration=score_pr.shape[1] / self.fs,
            perf_duration=perf_pr.shape[1] / self.fs,
            method=f"dtw-pianoroll-{self.metric}",
        )


# ---------------------------------------------------------------------------
# Chroma DTW Aligner
# ---------------------------------------------------------------------------

class ChromaDTWAligner:
    """
    Align audio performance to a MIDI score using 12-dimensional chroma
    features. More robust to timbre variations than raw piano-roll.

    Parameters
    ----------
    fs : int
        Analysis frame rate (fps). Determines hop_length = sr / fs.
    sr : int
        Audio sample rate.
    norm : bool
        L2-normalise chroma vectors before comparison.
    metric : str
        Distance metric ('cosine', 'euclidean').
    """

    def __init__(
        self,
        fs: int = 50,
        sr: int = 22050,
        norm: bool = True,
        metric: str = "cosine",
    ):
        self.fs = fs
        self.sr = sr
        self.norm = norm
        self.metric = metric

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def audio_to_chroma(self, y: np.ndarray) -> np.ndarray:
        """
        Compute CQT-based chroma from audio waveform.

        Returns
        -------
        chroma : (T, 12) float array
        """
        hop = self.sr // self.fs
        C = librosa.feature.chroma_cqt(y=y, sr=self.sr, hop_length=hop)
        chroma = C.T  # (T, 12)
        if self.norm:
            norms = np.linalg.norm(chroma, axis=1, keepdims=True)
            chroma = chroma / np.where(norms > 1e-8, norms, 1.0)
        return chroma.astype(np.float64)

    def midi_to_chroma(self, midi_obj: "pretty_midi.PrettyMIDI") -> np.ndarray:
        """
        Synthesize chroma from a PrettyMIDI score.

        Returns
        -------
        chroma : (T, 12) float array
        """
        # Use piano-roll as proxy for synthesis
        pr = midi_obj.get_piano_roll(fs=self.fs)  # (128, T)
        # Fold to chroma via pitch class summation
        chroma = np.zeros((pr.shape[1], 12), dtype=np.float64)
        for pitch in range(128):
            pc = pitch % 12
            chroma[:, pc] += pr[pitch]
        if self.norm:
            norms = np.linalg.norm(chroma, axis=1, keepdims=True)
            chroma = chroma / np.where(norms > 1e-8, norms, 1.0)
        return chroma

    # ------------------------------------------------------------------
    # Alignment
    # ------------------------------------------------------------------

    def align_audio_to_midi(
        self,
        y: np.ndarray,
        midi_obj: "pretty_midi.PrettyMIDI",
    ) -> AlignmentResult:
        """
        Align raw audio *y* to a PrettyMIDI reference score.

        Returns
        -------
        AlignmentResult
        """
        chroma_score = self.midi_to_chroma(midi_obj)   # (N, 12)
        chroma_perf = self.audio_to_chroma(y)          # (M, 12)
        return self._align_chromas(chroma_score, chroma_perf)

    def align_chromas(
        self,
        chroma_score: np.ndarray,
        chroma_perf: np.ndarray,
    ) -> AlignmentResult:
        """Align two pre-computed chroma matrices (N, 12) and (M, 12)."""
        return self._align_chromas(chroma_score, chroma_perf)

    def _align_chromas(
        self,
        chroma_score: np.ndarray,
        chroma_perf: np.ndarray,
    ) -> AlignmentResult:
        D, wp = _dtw_fast(chroma_score, chroma_perf, metric=self.metric)
        return AlignmentResult(
            wp=wp,
            cost_matrix=D,
            fs=self.fs,
            score_duration=chroma_score.shape[0] / self.fs,
            perf_duration=chroma_perf.shape[0] / self.fs,
            method=f"chroma-dtw-{self.metric}",
        )


# ---------------------------------------------------------------------------
# Quick demo / smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Generate synthetic piano-rolls and check alignment path shape
    rng = np.random.default_rng(42)
    n_pitches, N, M = 88, 200, 220
    score_pr = (rng.random((n_pitches, N)) > 0.9).astype(np.float32)
    perf_pr = (rng.random((n_pitches, M)) > 0.9).astype(np.float32)

    aligner = DTWAligner(fs=50, metric="cosine")
    result = aligner.align(score_pr, perf_pr)
    print(f"[DTWAligner] warping path length: {len(result.wp)}")
    print(f"  score_to_perf_time(1.0) = {result.score_to_perf_time(1.0):.3f} s")
    print(f"  method: {result.method}")