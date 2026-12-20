"""Shared TT2L run identities and unbinned circular Wasserstein distance."""
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parents[1]
ANALYSIS = Path.home() / "Ztautau/ml_pipeline"
EVE = Path.home() / "EveNet-private"
STATIC = ANALYSIS / "artifacts/ttbar_pair_anchor/top-classifier-comparison-run-01/inputs/pretrain/validation/policy-step-000000"
RUNS = {"nominal": "paper-ttbar-nu8-top-outer-p4-oracle30-refit500-plateau25-1gpu-batch2048-rollout32768-fit32768-k6-epoch115-run-01",
        "classifier": "paper-ttbar-classifier-only-refit500-batch2048-k6-epoch115-run-01",
        "truth": "paper-ttbar-p4-uniform70-winner30-reference500-epoch115-run-02"}
DIST = {"nu_pt": ("predict", "target", "pt", "GeV"), "nu_eta": ("predict", "target", "eta", "1"),
        "nu_phi": ("predict", "target", "phi", "rad"), "top_mass": ("top", "plot_truth_top", "mass", "GeV")}


def circular_w1(left, right):
    """Integrate the empirical CDF difference after its optimal constant shift (arXiv:0906.5499)."""
    period = 2 * np.pi
    left, right = (np.sort(np.mod(v.astype(np.float64), period)) for v in (left, right))
    points = np.unique(np.r_[0., left, right, period])
    widths = np.diff(points)
    delta = (np.searchsorted(left, points[:-1], side="right") / len(left)
             - np.searchsorted(right, points[:-1], side="right") / len(right))
    order = np.argsort(delta)
    median = delta[order[np.searchsorted(np.cumsum(widths[order]), period / 2)]]
    return float(np.dot(widths, np.abs(delta - median)))
