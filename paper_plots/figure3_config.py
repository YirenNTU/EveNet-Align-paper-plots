"""Data choices and physical layout of the ttbar figure."""
from config import FIGURES
from figure2_config import FIGURE2, PRINT

HISTORY = FIGURES["ttbar_reward_history"]
FPD_HISTORY = FIGURES["ttbar_fpd_history"]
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
STYLE = {**FIGURE2, "labels": {**FIGURE2["labels"], "pretrained": "EveNet f.t."}}
OBS = "pt_t1"
X_METRIC = {
    "metric": "fpd", "column": "fpd_ratio", "label": "Relative FPD",
    "limits": FPD_HISTORY["ylim"], "ticks": FPD_HISTORY["yticks"],
}
LAYOUT = {
    "width_mm": PRINT["text_mm"], "row_mm": (7, 77.5, 59),
    "top_widths": (40, 60), "top_gap": 0.065,
    "letter_pt": PRINT["letter_pt"], "key_pt": PRINT["legend_pt"],
    # Left, bottom, right and top margins inside each export.
    "plot_margin_pt": {"a": (32, 47, 5, 9), "b": (34, 47, 6, 9), "c": (32, 20, 6, 33)},
    "trajectory_ylim": (-0.68, 6.9),
    "guide": {"color": "0.73", "lw": 0.55, "zorder": 0},
    "steps": {
        "heights": (1.64, 1), "angle": 52, "label_pt": 7.0,
        "ratio_ylim": (1.29, 2.36), "gain_ylim": (-1.5, 9),
        "linewidth": PRINT["line_lw"], "label_offset_pt": 25.5,
    },
    "bars": {
        "gap_pt": 28, "side_margin": 0.55, "width": 0.11, "pair_gap": 0.052, "within_pair": 0.014,
        "key_gray": "0.45", "hatch": "/////", "hatch_width_pt": 0.55, "outline_pt": 0.62,
        "linscale": 0.50, "zero_pt": 6.8, "label_below": -100, "label_pt": 7.1,
        # Title, metrics, signed limits (%), linear half-width (%).
        "charts": [
            ("Reduction in FPD and $W_1$ (%)", ["fpd", *DIST], (-1000, 1000), 10),
            ("Reduction in unfolded uncertainty (%)", UNFOLD, (-10, 10), 0.1),
        ],
        "labels": {
            "fpd": "FPD", "nu_pt": r"$W_1(p_T^\nu)$", "nu_eta": r"$W_1(\eta^\nu)$",
            "nu_phi": r"$W_1(\phi^\nu)$", "top_mass": r"$W_1(m_t)$",
            "pt_t1": r"$p_T^{t_1}$", "pt_t2": r"$p_T^{t_2}$", "pt_tt": r"$p_T^{t\bar{t}}$",
            "y_tt": r"$y_{t\bar{t}}$", "dphi_ll": r"$|\Delta\phi_{\ell\ell}|/\pi$",
        },
    },
}
