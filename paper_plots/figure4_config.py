"""Data selections and print layout for the Z to tau pair spin measurements."""
from config import FIGURES
from figure2_config import PRINT
from figure3_config import STYLE
from styles.style import TAU_C

OFFSETS = FIGURES["tau_offsets"]
HISTORY = FIGURES["tau_history"]
BIAS = FIGURES["ztautau_polarization_shapes"]
FINAL_STEP = 17000
# Policy update, angular evaluation key, independent forward-fit key.
RUNS = {
    "pretrained": (0, "epoch287", "epoch287"),
    "hybrid": (FINAL_STEP, f"step{FINAL_STEP}", f"dgpo-step{FINAL_STEP}"),
}
INJECTIONS = {"minus": -1.0, "half": 0.5, "plus": 1.0}
OBSERVABLES = ("B_Ak", "B_Bk", "C_kk")
CORRELATIONS = tuple(TAU_C)
MARKERS = {"pretrained": STYLE["markers"]["pretrained"], "hybrid": ("o", 5.1)}

LAYOUT = {
    "width_mm": PRINT["text_mm"], "row_mm": (7, 60, 109),
    "top_widths": (40, 60), "top_gap": 0.06,
    "guide": {"color": "0.61", "lw": 0.6, "ls": (0, (4, 3)), "zorder": 0},
    # Left, bottom, right, top margins in physical points.
    "a": {
        "margin": (40, 32, 6, 18),
        "xlim": (0, 1.72), "xticks": (0.4, 0.1),
        "ylim": (0.1288, 0.1408), "yticks": (0.002, 0.0005),
        "arrow_color": "0.38", "arrow_lw": 0.9, "annotation_pt": 7.5,
    },
    "b": {
        "margin": (40, 32, 5, 18), "gaps": (6, 28),
        "displacement": 0.16, "marker_scale": 0.88, "capsize": 2.1, "error_lw": 0.9,
        "axes": {"B": ((-0.06, 0.21), 0.05, 0.01), "C": ((-0.52, 0.52), 0.2, 0.05)},
    },
    "c": {
        "margin": (40, 31, 5, 19), "column_gap": 8, "row_gap": 18,
        "xlim": (0, 17.5), "xticks": (4, 1), "ylim": (-3, 10.5), "yticks": (3, 1),
        "end_ms": 3.6, "annotation_pt": 7.6,
    },
}
