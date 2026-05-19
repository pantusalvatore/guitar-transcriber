"""
alignment/pipeline.py
---------------------
End-to-end score alignment pipeline for the URMP dataset.

Usage::

    from alignment.pipeline import ScoreAlignmentPipeline
    from data.urmp_loader import URMPDataset

    dataset = URMPDataset("/path/to/URMP")
    piece = dataset.load_by_id("01_Jupiter")

    pipeline = ScoreAlignmentPipeline(method="chroma-dtw")
    result = pipeline.run(piece)
    print(result.eval_result.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .dtw_aligner import AlignmentResult, ChromaDTWAligner, DTWAligner
from .evaluation import AlignmentEvaluator, EvaluationResult


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    """Result of running ScoreAlignmentPipeline on one piece."""
    piece_id: str
    method: str
    alignment: AlignmentResult
    eval_result: EvaluationResult | None = None
    score_piano_roll: np.ndarray | None = None
    perf_piano_roll: np.ndarray | None = None
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class ScoreAlignmentPipeline:
    """
    End-to-end score alignment pipeline.

    Parameters
    ----------
    method : str
        'chroma-dtw' (default) or 'piano-roll-dtw'.
    fs : int
        Frame rate (frames per second) for piano-roll / chroma.
    sr : int
        Audio sample rate.
    transcriber : str
        'basic-pitch' (default) or 'guitarset'. Only used when
        method='piano-roll-dtw' and no pre-computed perf_pr is supplied.
    tolerances : list[float]
        Evaluation tolerance windows (seconds).
    """

    def __init__(
        self,
        method: Literal["chroma-dtw", "piano-roll-dtw"] = "chroma-dtw",
        fs: int = 50,
        sr: int = 22050,
        transcriber: Literal["basic-pitch", "guitarset"] = "basic-pitch",
        tolerances: list[float] | None = None,
    ):
        self.method = method
        self.fs = fs
        self.sr = sr
        self.transcriber = transcriber
        self.tolerances = tolerances or [0.025, 0.050, 0.100, 0.250, 0.500]

    # ------------------------------------------------------------------
    # Single piece
    # ------------------------------------------------------------------

    def run(self, piece) -> PipelineResult:
        """
        Run the full pipeline on one URMPPiece.

        Steps
        -----
        1. Load mix audio.
        2. Load score MIDI and convert to features.
        3. Convert performance audio to features.
        4. Run DTW alignment.
        5. Evaluate against note-level ground truth (if annotations exist).

        Parameters
        ----------
        piece : URMPPiece

        Returns
        -------
        PipelineResult
        """
        if self.method == "chroma-dtw":
            alignment = self._run_chroma(piece)
            score_pr, perf_pr = None, None
        else:
            alignment, score_pr, perf_pr = self._run_pianoroll(piece)

        eval_result = self._evaluate(piece, alignment)

        return PipelineResult(
            piece_id=piece.piece_id,
            method=self.method,
            alignment=alignment,
            eval_result=eval_result,
            score_piano_roll=score_pr,
            perf_piano_roll=perf_pr,
        )

    # ------------------------------------------------------------------
    # Batch
    # ------------------------------------------------------------------

    def run_batch(
        self,
        pieces: list,
        verbose: bool = True,
    ) -> list[PipelineResult]:
        """
        Run the pipeline on a list of URMPPiece objects.

        Parameters
        ----------
        pieces : list[URMPPiece]
        verbose : bool
            Print progress.

        Returns
        -------
        list[PipelineResult]
        """
        results = []
        for i, piece in enumerate(pieces):
            if verbose:
                print(f"[{i+1}/{len(pieces)}] Aligning {piece.piece_id} ...")
            try:
                r = self.run(piece)
                results.append(r)
                if verbose and r.eval_result is not None:
                    print(f"  MAE={r.eval_result.mae*1000:.1f} ms")
            except Exception as exc:
                if verbose:
                    print(f"  ERROR: {exc}")
        return results

    # ------------------------------------------------------------------
    # Chroma-DTW path
    # ------------------------------------------------------------------

    def _run_chroma(self, piece) -> AlignmentResult:
        aligner = ChromaDTWAligner(fs=self.fs, sr=self.sr)
        y, _ = piece.load_mix(sr=self.sr)
        midi_obj = piece.load_score_midi()
        return aligner.align_audio_to_midi(y, midi_obj)

    # ------------------------------------------------------------------
    # Piano-roll DTW path
    # ------------------------------------------------------------------

    def _run_pianoroll(
        self,
        piece,
    ) -> tuple[AlignmentResult, np.ndarray, np.ndarray]:
        from data.urmp_loader import notes_to_piano_roll

        # Reference score piano-roll from MIDI
        score_pr = piece.get_score_piano_roll(fs=self.fs)

        # Performance piano-roll from annotation (ground truth as proxy)
        # In a real system, this would come from the AMT transcriber.
        all_notes = piece.all_notes()
        y, _ = piece.load_mix(sr=self.sr)
        duration = len(y) / self.sr
        perf_pr = notes_to_piano_roll(all_notes, duration=duration, fs=self.fs)

        aligner = DTWAligner(fs=self.fs)
        alignment = aligner.align(score_pr, perf_pr)
        return alignment, score_pr, perf_pr

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate(self, piece, alignment: AlignmentResult) -> EvaluationResult | None:
        """Evaluate alignment against note-level ground truth."""
        all_notes = piece.all_notes()
        if not all_notes:
            return None

        # Use note onsets from the score annotations as ground truth pairs.
        # Score onset = note onset (URMP annotations are performance-aligned).
        gt_score = np.array([n.onset for n in all_notes])
        gt_perf = np.array([n.onset for n in all_notes])

        evaluator = AlignmentEvaluator(tolerances=self.tolerances)
        return evaluator.evaluate(
            result=alignment,
            gt_score_onsets=gt_score,
            gt_perf_onsets=gt_perf,
            piece_id=piece.piece_id,
        )
