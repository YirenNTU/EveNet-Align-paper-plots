"""Data selections and print layout for the Z to tau pair spin measurements."""
from config import FIGURES
from figure2_config import PRINT
from figure3_config import STYLE
from styles.style import TAU_B, TAU_C

OFFSETS = FIGURES["tau_offsets"]
HISTORY = FIGURES["tau_history"]
HOLDOUT = FIGURES["tau_final"]
BIAS = FIGURES["ztautau_polarization_shapes"]
FINAL_STEP = 17000
# Policy update, angular evaluation key, independent forward-fit key.
RUNS = {
    "pretrained": (0, "epoch287", "epoch287"),
    "hybrid": (FINAL_STEP, f"step{FINAL_STEP}", f"dgpo-step{FINAL_STEP}"),
}
INJECTIONS = {"minus": -1.0, "half": 0.5, "plus": 1.0}
# The original shape table already includes the analyzing-power sign.
OVERLAP = {
    "events": {"sm": 434824, "minus": 196834, "half": 177143, "plus": 160912},
    "bins": 10, "compact_sample": "plus",
    "decay_label": {
        "hadronic": r"$\tau\to\pi\nu,\ \tau\to\rho\nu$",
        "leptonic": r"$\tau\to e\nu\bar{\nu},\ \tau\to\mu\nu\bar{\nu}$",
    },
    "metric_columns": {"pretrained": "pretrain", "hybrid": "phypo"},
}
OBSERVABLES = ("B_Ak", "B_Bk", "C_kk")
POLARIZATIONS = tuple(TAU_B)
CORRELATIONS = tuple(TAU_C)
MARKERS = {"pretrained": STYLE["markers"]["pretrained"], "hybrid": ("o", 5.1)}

LAYOUT = {
    "width_mm": PRINT["text_mm"], "legend_mm": 7, "xlabel_y": 6,
    "left_fraction": {"main": 0.45, "full": 0.485, "compact": 0.48},
    "guide": {"color": "0.61", "lw": 0.6, "ls": (0, (4, 3)), "zorder": 0},
    "holdout": {"marker": "D", "mfc": "white", "mew": 1.0, "ms": 4.1, "ls": "none", "zorder": 5},
    # Left, bottom, right, top margins in physical points.
    "a": {
        "margin": (40, 26, 6, 18), "min_height_mm": 51,
        "xlim": (0, 18), "xticks": (4, 1), "ylim": (-3, 12.5), "yticks": (3, 1),
        "annotation_pt": 7.6, "band_alpha": 0.17, "label_y": 0.947,
        # Observable colors are independent of the model and MC swatches.
        "curves": {
            "polarization": ("Polarization", "#982F41"),
            "spin_correlation": ("Spin correlation", "#244F86"),
            "concurrence": ("Concurrence", "#B15D06"),
        },
    },
    "b": {
        "heading_pt": 8.0, "heading_space": 11,
        "margin": (40, 32, 6, 18), "column_gap": 12, "row_gap": 30,
        "density_range": (0, 1.45), "density_ticks": (0, 0.3, 0.6, 0.9, 1.2),
        "scores": {
            "tv": {"key": "tv_pp", "label": "TV", "digits": 2, "unit": "%",
                   "size": 7.5, "inset": (5.2, 4.0), "pitch": 8.8},
            "w1": {"key": "w1_binned", "label": r"$W_1^{\rm bin}$", "digits": 3, "unit": "",
                   "size": 7.0, "inset": (4.1, 3.0), "pitch": 9.5},
        },
        "text_brightness": {"pretrained": 0.80, "hybrid": 0.92},
        "truth_lw": 0.7, "model_lw": {"pretrained": 1.05, "hybrid": 0.92},
        "full": {"margin": (40, 32, 17, 18), "row_gap": 6,
                 "titles": {"hadronic": r"Hadronic $\tau$", "leptonic": r"Leptonic $\tau$"}},
        "large_range": (0, 1.10), "large_ticks": (0, 0.2, 0.4, 0.6, 0.8, 1.0),
    },
    "bias": {
        "width_mm": 109, "row_mm": (7, 60), "margin": (40, 32, 5, 18), "gaps": (6, 28),
        "displacement": 0.16, "marker_scale": 0.88, "capsize": 2.1, "error_lw": 0.9,
        "axes": {"B": ((-0.06, 0.21), 0.05, 0.01), "C": ((-0.52, 0.52), 0.2, 0.05)},
    },
    "c": {
        "margin": (33, 32, 4, 18), "column_gap": 6, "row_gap": 18,
        "xlim": (0, 18), "xticks": (4, 1), "ylim": (-3, 10.5), "yticks": (3, 1),
        "annotation_pt": 7.6,
    },
}
