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

# All three lower axes have the same physical height. Only the last needs tick labels.
CHECK_HEIGHT = 53
CHECK_TOP = 6
CHECK_BOTTOM = {"b": 1, "c": 1, "d": 18}
PAIR_OFFSETS = {"uncalibrated": (-0.30, 0.11), "calibrated": (-0.11, 0.30)}
COVERAGE = {"nominal": 0.6827, "level": 0.95}
REFERENCE_BAND = "#EEEEEE"
GUIDE = {"color": "0.58", "ls": (0, (4, 3)), "lw": 0.75, "zorder": 0}

LAYOUT = {
    "width_mm": PRINT["text_mm"],
    # Heights, margins and gaps are in physical points.
    "heights": {"legend": 19, "a": 250,
                **{key: CHECK_TOP + CHECK_HEIGHT + margin for key, margin in CHECK_BOTTOM.items()}},
    "left": 58, "right": 5, "ylabel_x": 26,
    "guide": GUIDE,
    "separator": {"color": "0.78", "lw": 0.55, "zorder": 0},
    "polarization_boundary": {"color": "0.55", "lw": 0.65},
    "coefficient_pt": 8.3, "status_legend_color": "#444444",
    "grid": {
        "spine_pt": 0.5, "ideal": {**GUIDE, "color": "#969696", "lw": 0.68},
        "divider": {"color": "0.60", "lw": 0.45, "ls": (0, (6, 4))},
        "bias_divider": {"color": "0.77", "lw": 0.45, "ls": "-"},
        "bottom": 26, "top": 2, "bias_fraction": 0.39, "label_pt": 7.5, "ylabel_x": 27,
        "xlim": (-4.2, 4.2), "xticks": (-3, 0, 3),
        "fitted_shift": {"ylim": (-4.6, 4.6), "ticks": (-3, 0, 3), "label": "Fitted shift"},
        "bias": {"ylim": (-0.34, 0.34), "ticks": (-0.2, 0, 0.2), "label": "Bias", "zero_lw": 0.53},
        "fit_lw": 0.85, "fit_alpha": 0.68, "marker_pt": (4.65, 2.12),
        "cap_pt": (1.9, 1.2), "error_lw": (0.85, 0.55),
    },
    "pull": {
        "ylim": (-1.7, 1.7), "ticks": (-1, 0, 1), "minor": 0.5, "ref": 0, "label": "Pull",
        "band": (-1, 1), "shade": REFERENCE_BAND, "guide": {"ls": "-", "lw": 0.5, "color": "0.53"},
        "whiskers": {"uncalibrated": (0, (2.5, 1.55)), "calibrated": "-"},
    },
    "coverage": {
        "half_range": 5.65, "ticks": (64, 66, 68, 70, 72), "minor": 1,
        "ref": 100*COVERAGE["nominal"], "label": "Coverage\n[%]", "shade": REFERENCE_BAND,
    },
    "precision": {
        "ylim": (-2, 7.5), "ticks": (0, 2, 4, 6), "minor": 0.5,
        "ref": 0, "label": "Uncertainty\nreduction [%]",
        "uncalibrated": {"ls": (0, (4, 2)), "lw": 1.0, "color": "#A796B3"},
        "calibrated": {"ls": "-", "lw": 1.1, "color": "#69447D"},
    },
    "measurements": {"marker_pt": (4.1, 3.1), "cap_pt": 1.8, "error_lw": 0.9},
}
