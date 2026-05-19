"""
alignment/evaluation.py
-----------------------
Quantitative evaluation of score alignment results.

Metrics implemented
-------------------
- **Alignment accuracy** at tolerance τ: fraction of ground-truth note
  onsets whose estimated alignment error ≤ τ seconds.
- **Precision** and **Recall** (note-level) at tolerance τ.
- **Mean absolute error (MAE)** and **median absolute error (MedAE)** over
  all aligned note onsets.
- **Error curve**: per-event alignment error across the piece.

All metrics follow the methodology described in:
    Ewert et al. (2009), "High-resolution audio synchronization using chroma
    onset features", ICASSP.

And the evaluation framework of the MIREX Score Following task.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .dtw_aligner import AlignmentResult


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class EvaluationResult:
    """
    Stores all computed evaluation metrics for one alignment run.

    Attributes
    ----------
    tolerances : list[float]
        The τ values (seconds) at which acc/P/R were computed.
    accuracy : dict[float, float]
        Alignment accuracy at each tolerance τ.
    precision : dict[float, float]
        Note-level precision at each tolerance τ.
    recall : dict[float, float]
        Note-level recall at each tolerance τ.
    mae : float
        Mean absolute alignment error (seconds).
    med_ae : float
        Median absolute alignment error (seconds).
    errors : np.ndarray
        Per-event absolute error array (seconds).
    piece_id : str
        Identifier of the evaluated piece.
    method : str
        Alignment method identifier.
    """

    tolerances: list[float]
    accuracy: dict[float, float] = field(default_factory=dict)
    precision: dict[float, float] = field(default_factory=dict)
    recall: dict[float, float] = field(default_factory=dict)
    mae: float = 0.0
    med_ae: float = 0.0
    errors: np.ndarray = field(default_factory=lambda: np.array([]))
    piece_id: str = ""
    method: str = ""

    def summary(self, tau: float = 0.05) -> str:
        """Return a human-readable summary string for a given tolerance."""
        acc = self.accuracy.get(tau, float("nan"))
        prec = self.precision.get(tau, float("nan"))
        rec = self.recall.get(tau, float("nan"))
        f1 = (
            2 * prec * rec / (prec + rec)
            if (prec + rec) > 0
            else float("nan")
        )
        lines = [
            f"Piece : {self.piece_id or 'N/A'}",
            f"Method: {self.method or 'N/A'}",
            f"τ = {tau*1000:.0f} ms",
            f"  Accuracy  : {acc:.3f}",
            f"  Precision : {prec:.3f}",
            f"  Recall    : {rec:.3f}",
            f"  F1        : {f1:.3f}",
            f"  MAE       : {self.mae*1000:.1f} ms",
            f"  MedAE     : {self.med_ae*1000:.1f} ms",
            f"  N events  : {len(self.errors)}",
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Serialise to a flat dict (convenient for DataFrame construction)."""
        d: dict = {
            "piece_id": self.piece_id,
            "method": self.method,
            "mae_ms": self.mae * 1000,
            "med_ae_ms": self.med_ae * 1000,
            "n_events": len(self.errors),
        }
        for tau in self.tolerances:
            d[f"acc_{int(tau*1000)}ms"] = self.accuracy.get(tau, float("nan"))
            d[f"prec_{int(tau*1000)}ms"] = self.precision.get(tau, float("nan"))
            d[f"rec_{int(tau*1000)}ms"] = self.recall.get(tau, float("nan"))
        return d


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class AlignmentEvaluator:
    """
    Evaluate DTW alignment results against ground-truth annotations.

    Parameters
    ----------
    tolerances : list[float]
        Tolerance windows τ in seconds (e.g. [0.05, 0.10, 0.25, 0.50]).
    """

    DEFAULT_TOLERANCES = [0.025, 0.050, 0.100, 0.250, 0.500]

    def __init__(self, tolerances: list[float] | None = None):
        self.tolerances = tolerances or self.DEFAULT_TOLERANCES

    # ------------------------------------------------------------------
    # Main evaluation entry point
    # ------------------------------------------------------------------

    def evaluate(
        self,
        result: AlignmentResult,
        gt_score_onsets: np.ndarray,
        gt_perf_onsets: np.ndarray,
        piece_id: str = "",
    ) -> EvaluationResult:
        """
        Evaluate an AlignmentResult against ground-truth onset pairs.

        Parameters
        ----------
        result : AlignmentResult
            Output of a DTWAligner.align() call.
        gt_score_onsets : (K,) array
            Ground-truth note onset times in the *score* (seconds).
        gt_perf_onsets : (K,) array
            Corresponding ground-truth onset times in the *performance*
            (seconds).
        piece_id : str
            Optional identifier for the piece.

        Returns
        -------
        EvaluationResult
        """
        gt_score_onsets = np.asarray(gt_score_onsets, dtype=float)
        gt_perf_onsets = np.asarray(gt_perf_onsets, dtype=float)

        # Per-event alignment errors
        errors = result.alignment_error_curve(gt_score_onsets, gt_perf_onsets)

        # Aggregate metrics
        mae = float(np.mean(errors)) if len(errors) > 0 else float("nan")
        med_ae = float(np.median(errors)) if len(errors) > 0 else float("nan")

        accuracy: dict[float, float] = {}
        precision: dict[float, float] = {}
        recall: dict[float, float] = {}

        for tau in self.tolerances:
            acc, prec, rec = self._compute_prf(errors, tau)
            accuracy[tau] = acc
            precision[tau] = prec
            recall[tau] = rec

        return EvaluationResult(
            tolerances=self.tolerances,
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            mae=mae,
            med_ae=med_ae,
            errors=errors,
            piece_id=piece_id,
            method=result.method,
        )

    def evaluate_multi(
        self,
        results_and_gt: Sequence[tuple[AlignmentResult, np.ndarray, np.ndarray, str]],
    ) -> list[EvaluationResult]:
        """
        Evaluate multiple pieces at once.

        Parameters
        ----------
        results_and_gt : list of (result, gt_score_onsets, gt_perf_onsets, piece_id)

        Returns
        -------
        list[EvaluationResult]
        """
        return [
            self.evaluate(res, sc, pf, pid)
            for res, sc, pf, pid in results_and_gt
        ]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_prf(
        errors: np.ndarray,
        tau: float,
    ) -> tuple[float, float, float]:
        """
        Compute accuracy, precision, recall at tolerance τ.

        For score alignment, 'correct' means |estimated_perf - gt_perf| ≤ τ.

        - Accuracy  = correctly aligned / total GT events
        - Precision = correctly aligned / total estimated events  (here same
          as accuracy since we have 1-to-1 mapping from the warping path)
        - Recall    = correctly aligned / total GT events         (same)

        Note: if the warping path provides exactly one estimate per GT event,
        precision == recall == accuracy. They diverge when multiple estimates
        are produced per GT event (not the case with standard DTW backtrace).
        """
        if len(errors) == 0:
            return 0.0, 0.0, 0.0

        n_correct = int(np.sum(errors <= tau))
        n_total = len(errors)
        accuracy = n_correct / n_total
        precision = n_correct / n_total  # 1-to-1 mapping
        recall = n_correct / n_total
        return accuracy, precision, recall


# ---------------------------------------------------------------------------
# Aggregate across pieces
# ---------------------------------------------------------------------------

def aggregate_results(
    eval_results: list[EvaluationResult],
    tolerances: list[float] | None = None,
) -> dict[str, float]:
    """
    Compute mean metrics across a list of EvaluationResult objects.

    Returns a flat dict with keys like 'mean_acc_50ms', 'mean_mae_ms', etc.
    """
    if not eval_results:
        return {}

    tols = tolerances or eval_results[0].tolerances
    agg: dict[str, list[float]] = {
        "mae_ms": [],
        "med_ae_ms": [],
    }
    for tau in tols:
        key = int(tau * 1000)
        agg[f"acc_{key}ms"] = []
        agg[f"prec_{key}ms"] = []
        agg[f"rec_{key}ms"] = []

    for er in eval_results:
        agg["mae_ms"].append(er.mae * 1000)
        agg["med_ae_ms"].append(er.med_ae * 1000)
        for tau in tols:
            key = int(tau * 1000)
            agg[f"acc_{key}ms"].append(er.accuracy.get(tau, float("nan")))
            agg[f"prec_{key}ms"].append(er.precision.get(tau, float("nan")))
            agg[f"rec_{key}ms"].append(er.recall.get(tau, float("nan")))

    return {f"mean_{k}": float(np.nanmean(v)) for k, v in agg.items()}


# ---------------------------------------------------------------------------
# Visualisation helpers (matplotlib, optional)
# ---------------------------------------------------------------------------

def plot_error_curve(
    errors: np.ndarray,
    tolerances: list[float] | None = None,
    title: str = "Alignment Error Curve",
    ax=None,
):
    """
    Plot sorted absolute alignment errors with tolerance thresholds.

    Parameters
    ----------
    errors : (K,) array of absolute errors (seconds)
    tolerances : list of τ values to draw as horizontal lines
    title : plot title
    ax : matplotlib Axes object (created if None)

    Returns
    -------
    ax : matplotlib Axes
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("matplotlib is required for plotting. pip install matplotlib")

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    sorted_errors = np.sort(errors) * 1000  # convert to ms
    ax.plot(sorted_errors, linewidth=1.5, color="steelblue", label="Error (ms)")
    ax.fill_between(
        range(len(sorted_errors)),
        sorted_errors,
        alpha=0.2,
        color="steelblue",
    )

    tols = tolerances or [0.05, 0.10, 0.25]
    colors = ["green", "orange", "red", "purple"]
    for tau, color in zip(tols, colors):
        ax.axhline(
            tau * 1000,
            color=color,
            linestyle="--",
            linewidth=1.2,
            label=f"τ = {int(tau*1000)} ms",
        )

    ax.set_xlabel("Event index (sorted by error)")
    ax.set_ylabel("Absolute error (ms)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax


def plot_aligned_piano_rolls(
    score_pr: np.ndarray,
    perf_pr: np.ndarray,
    wp: np.ndarray,
    fs: int = 50,
    pitch_range: tuple[int, int] = (21, 109),
    title: str = "Aligned Piano-Rolls",
    ax=None,
):
    """
    Visualise the warping path on top of the cost matrix / piano-rolls.

    Parameters
    ----------
    score_pr : (n_pitches, N) score piano-roll
    perf_pr  : (n_pitches, M) performance piano-roll
    wp       : (L, 2) warping path (score_frame, perf_frame)
    fs       : frame rate
    pitch_range : (low, high) MIDI pitch bounds
    title    : plot title
    ax       : matplotlib Axes (created if None)
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        raise ImportError("matplotlib is required for plotting.")

    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[4, 1],
        height_ratios=[1, 4],
        hspace=0.05,
        wspace=0.05,
    )

    # Score on top (time axis = columns)
    ax_score = fig.add_subplot(gs[0, 0])
    t_score = np.arange(score_pr.shape[1]) / fs
    ax_score.imshow(
        score_pr,
        aspect="auto",
        origin="lower",
        cmap="Greys",
        extent=[t_score[0], t_score[-1], pitch_range[0], pitch_range[1]],
    )
    ax_score.set_title(title)
    ax_score.set_ylabel("MIDI pitch (score)")
    ax_score.xaxis.set_visible(False)

    # Performance on right (transposed)
    ax_perf = fig.add_subplot(gs[1, 1])
    t_perf = np.arange(perf_pr.shape[1]) / fs
    ax_perf.imshow(
        perf_pr.T,
        aspect="auto",
        origin="lower",
        cmap="Greys",
        extent=[pitch_range[0], pitch_range[1], t_perf[0], t_perf[-1]],
    )
    ax_perf.set_xlabel("MIDI pitch (performance)")
    ax_perf.yaxis.set_visible(False)

    # Warping path in the main (bottom-left) panel
    from scipy.spatial.distance import cdist
    X = score_pr.T.astype(np.float64) + 1e-9
    Y = perf_pr.T.astype(np.float64) + 1e-9
    C = cdist(X, Y, metric="cosine")
    ax_wp = fig.add_subplot(gs[1, 0])
    ax_wp.imshow(
        C.T,
        aspect="auto",
        origin="lower",
        cmap="hot_r",
        extent=[t_score[0], t_score[-1], t_perf[0], t_perf[-1]],
    )
    # Draw warping path
    wp_score_t = wp[:, 0] / fs
    wp_perf_t = wp[:, 1] / fs
    ax_wp.plot(wp_score_t, wp_perf_t, color="cyan", linewidth=1.5, label="Warping path")
    ax_wp.set_xlabel("Score time (s)")
    ax_wp.set_ylabel("Performance time (s)")
    ax_wp.legend(loc="upper left", fontsize=8)

    # Hide unused corner
    fig.add_subplot(gs[0, 1]).axis("off")

    return fig