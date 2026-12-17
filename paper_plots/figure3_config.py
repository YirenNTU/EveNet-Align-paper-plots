"""Data choices and physical layout of the ttbar figure."""
from config import FIGURES
from figure2_config import FIGURE2, PRINT

HISTORY = FIGURES["ttbar_reward_history"]
ABLATION = FIGURES["ttbar_ablation"]
BINS = FIGURES["ttbar_unfolding_bins"]
TABLE = "data/ttbar/figure3/table-v.csv"
DIST = HISTORY["dist_observables"]
UNFOLD = ABLATION["unfold_observables"]
METRICS = ["fpd", *DIST, *UNFOLD]
# Manuscript information source, Figure 2 model key, native DGPO and PIDM runs.
RUNS = {
    "Population": ("Classifier", "classifier", ("classifier", 3000), ("velocity60", 60)),
    "Oracle": ("p4 (MC truth)", "truth", ("truth", 3750), ("b1", 3182)),
    "Hybrid": ("Classifier + p4", "hybrid", ("nominal", 7300), ("c2", 60)),
}
STYLE = FIGURE2
LAYOUT = {
    "width_mm": PRINT["text_mm"], "height_mm": 127,
    "top_widths": (45, 55), "row_heights": (7, 61, 59),
    "top_gap": 0.065, "letter_pt": PRINT["letter_pt"], "key_pt": PRINT["legend_pt"],
    "plot_margin_pt": {"a": (38, 30, 5, 7.5), "b": (31, 30, 5, 7.5)},
    "xlim": (0.196, 4.42), "ylim": (0.9305, 1.008),
    "x_ticks": [0.25, 0.5, 1, 2, 4],
    "step_labels": {"classifier": (0, 7, "center"), "truth": (-6, -3, "right"),
                    "hybrid": (-6, -2, "right")},
    "mass_labels": ["<400", "400–500", "500–800", "≥800"],
    "mass_markers": ["o", "s", "^", "D"],
    "mass_shades": [0.45, 0.2, 0.0, -0.38],
    "gain_limits": (-0.5, 8.95),
    "heatmap": {
        "headings": ["Distributional fidelity improvement (%)", "Unfolded uncertainty reduction (%)"],
        "labels": [
            "FPD", r"$W_1(p_T^\nu)$", r"$W_1(\eta^\nu)$", r"$W_1(\phi^\nu)$", r"$W_1(m_t)$",
            r"$p_T^{t_1}$", r"$p_T^{t_2}$", r"$p_T^{t\bar{t}}$", r"$y_{t\bar{t}}$", r"$|\Delta\phi_{\ell\ell}|/\pi$",
        ],
        "limits": [90, 7], "ticks": [[-90, -45, 0, 45, 90], [-7, -3.5, 0, 3.5, 7]],
        "colors": ["#A54227", "#FFFFFF", "#285784"],
        "left_pt": 92, "right_pt": 4.5, "group_gap_pt": 10, "pair_gap_pt": 3.5,
        "top_pt": 37, "bottom_pt": 28, "cell_gap_pt": 0.95,
    },
}
