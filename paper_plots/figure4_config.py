"""Frozen spin inputs and physical layout at REVTeX print size."""
from config import FIGURES
from figure2_config import PRINT
from figure3_config import STYLE
from styles.style import TAU_B, TAU_C

VALIDATION = FIGURES["tau_validation"]
ABLATION = FIGURES["tau_ablation"]
ABLATION_SHA256 = "31c759180ff2f1597f590fe0a40bb9b3e4e2f96714696117d4330885a00a9a83"
PROVENANCE_SHA256 = "36b7b846390d92d20fd7eaaf2eec86e1f5c6add90609fb1b7f464e3b689f9df3"
BASELINE, COMBINED = VALIDATION["models"]
ORACLE = "Oracle3000"
MODELS = {
    BASELINE: VALIDATION["models"][BASELINE],
    ORACLE: ("Oracle only (3,000 steps)", STYLE["colors"]["truth"], "^"),
    COMBINED: ("Combined reward (7,500 steps)", *VALIDATION["models"][COMBINED][1:]),
}
COEFFICIENTS = TAU_B + TAU_C
FAMILIES = {"B": TAU_B, "C": TAU_C, "all": COEFFICIENTS}
GROUP = 3
# Read polarizations down the first two columns, then correlations across the matrix.
GRID = [[TAU_B[i], TAU_B[GROUP+i], *TAU_C[i*GROUP:(i+1)*GROUP]] for i in range(GROUP)]

# All three lower axes have the same physical height. In the grouped view (c) carries the coefficient labels.
CHECK_HEIGHT = 53
CHECK_TOP = 6
CHECK_BOTTOM = {"b": 1, "c": 1, "d": 19}
PAIR_OFFSETS = {"uncalibrated": (-0.36, -0.066, 0.228), "calibrated": (-0.228, 0.066, 0.36)}
COVERAGE = {"nominal": 0.6827, "level": 0.95}
REFERENCE_BAND = "#EEEEEE"
GUIDE = {"color": "0.58", "ls": (0, (4, 3)), "lw": 0.75, "zorder": 0}

LAYOUT = {
    "width_mm": PRINT["text_mm"],
    # Heights, margins and gaps are in physical points.
    # Keep the top of (d) on a 3 pt hatch repeat for both assembled and standalone PDFs.
    "heights": {"legend": 20, "a": 250,
                **{key: CHECK_TOP + CHECK_HEIGHT + margin for key, margin in CHECK_BOTTOM.items()}},
    "left": 58, "right": 5, "ylabel_x": 26,
    "guide": GUIDE,
    "separator": {"color": "0.78", "lw": 0.55, "zorder": 0},
    "polarization_boundary": {"color": "0.55", "lw": 0.65},
    "coefficient_pt": 8.3, "status_legend_color": "#444444",
    "legend": {"fontsize": 7.0, "handlelength": 2.0, "columnspacing": 0.8, "handletextpad": 0.4},
    "grid": {
        "spine_pt": 0.5, "ideal": {**GUIDE, "color": "#969696", "lw": 0.68},
        "divider": {"color": "0.77", "lw": 0.45, "ls": "-"},
        "bottom": 26, "top": 2, "bias_fraction": 0.39, "label_pt": 7.5, "ylabel_x": 27,
        "xlim": (-4.2, 4.2), "xticks": (-3, 0, 3),
        "fitted_shift": {"ylim": (-4.6, 4.6), "ticks": (-3, 0, 3), "label": "Fitted shift"},
        "bias": {"ylim": (-0.34, 0.34), "ticks": (-0.2, 0, 0.2), "label": "Bias", "zero_lw": 0.53},
        "fit_lw": 0.8, "fit_alpha": 0.68, "marker_pt": (5.15, 4.35, 2.75),
        "cap_pt": (2.1, 1.65, 1.1), "error_lw": (0.75, 0.65, 0.55),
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
        "ylim": (-1.9, 10), "ticks": (0, 2, 4, 6, 8), "minor": 1,
        "ref": 0, "label": "Uncertainty\nreduction [%]",
        "guide": {"ls": "-", "lw": 0.55, "color": "0.45"},
        "hatch": "////", "hatch_lw": 0.55, "width": 0.325, "offset": 0.193, "inner_fraction": 0.56,
        "outline_lw": 0.55, "tint": 0.14, "error_color": "#252129",
        "cap_pt": 1.6, "error_lw": 0.8,
        # Hatched outline and solid fill in left-to-right order.
        "arms": {ORACLE: ("#CD967C", MODELS[ORACLE][1]), COMBINED: ("#A796B3", "#69447D")},
    },
    "reward_comparison": {
        "ylim": (0, 5.5), "ticks": (0, 2, 4), "minor": 0.5,
        "label": "Mean uncertainty\nreduction [%]", "label_pt": 7.5, "ylabel_x": 26,
        "groups": {"B": r"Polarization $B_i^{A,B}$", "C": r"Spin correlation $C_{ij}$", "all": "All 15"},
        "width": 0.245, "offset": 0.16,
    },
    "measurements": {"marker_pt": (3.1, 3.4, 2.75), "cap_pt": 1.2, "error_lw": 0.73},
}
