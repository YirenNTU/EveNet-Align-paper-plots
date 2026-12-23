"""Frozen spin inputs and physical layout at REVTeX print size."""
from config import FIGURES
from figure2_config import PRINT
from figure3_config import STYLE
from styles.style import TAU_B, TAU_C

VALIDATION = FIGURES["tau_validation"]
PROVENANCE_SHA256 = "36b7b846390d92d20fd7eaaf2eec86e1f5c6add90609fb1b7f464e3b689f9df3"
MODELS = VALIDATION["models"]  # Label, colour, marker in baseline and combined-reward order.
BASELINE, COMBINED = MODELS
COEFFICIENTS = TAU_B + TAU_C
GROUP = 3
# Read polarizations down the first two columns, then correlations across the matrix.
GRID = [[TAU_B[i], TAU_B[GROUP+i], *TAU_C[i*GROUP:(i+1)*GROUP]] for i in range(GROUP)]

LAYOUT = {
    "width_mm": PRINT["text_mm"],
    # Heights, margins and gaps are in physical points.
    "heights": {"legend": 19, "a": 250, "b": 149, "c": 88},
    "left": 58, "right": 5, "ylabel_x": 26,
    "guide": {"color": "0.58", "ls": (0, (4, 3)), "lw": 0.75, "zorder": 0},
    "separator": {"color": "0.78", "lw": 0.55, "zorder": 0},
    "polarization_boundary": {"color": "0.55", "lw": 0.65},
    "coefficient_pt": 8.3,
    "grid": {
        "gap": (5.5, 6.5), "bottom": 26, "top": 2, "bias_fraction": 0.39, "label_pt": 7.7,
        "xlim": (-4.2, 4.2), "xticks": (-3, 0, 3), "xminor": 1,
        "fitted_shift": {"ylim": (-4.6, 4.6), "ticks": (-3, 0, 3), "minor": 1, "label": "Fitted shift"},
        "bias": {"ylim": (-0.34, 0.34), "ticks": (-0.2, 0, 0.2), "minor": 0.1, "label": "Bias"},
        "fit_lw": 0.95, "marker_pt": (4, 2.25), "cap_pt": 1.7, "error_lw": 0.68,
    },
    "checks": {
        "top": 6, "bottom": 1, "offset": 0.13,
        "mean": {"ylim": (-0.072, 0.072), "ticks": (-0.05, 0, 0.05), "minor": 0.01,
                 "ref": 0, "label": "Pull mean"},
        "width": {"ylim": (0.94, 1.10), "ticks": (0.96, 1, 1.04, 1.08), "minor": 0.01,
                  "ref": 1, "label": "Pull width"},
        "coverage_pct": {"ylim": (65.5, 70.8), "ticks": (66, 68, 70), "minor": 0.5,
                         "ref": 68.27, "label": "Coverage\n[%]"},
    },
    "precision": {
        "top": 7, "bottom": 18,
        "ylim": (-2, 7.5), "ticks": (0, 2, 4, 6), "minor": 0.5,
        "ref": 0, "label": "Uncertainty\nreduction [%]",
        "uncalibrated": {"ls": (0, (4, 2)), "lw": 1.0},
        "calibrated": {"ls": "-", "lw": 1.1},
    },
    "measurements": {"marker_pt": (4.1, 3.1), "cap_pt": 1.8, "error_lw": 0.9},
}
