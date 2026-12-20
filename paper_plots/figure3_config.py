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
TRAINING = ("DGPO", "PIDM")
SCRATCH = {"arm": "scratch", "label": "Scratch", "guidance": "—", "color": "#596368"}
# Manuscript information source, Figure 2 model key, native DGPO and PIDM runs.
RUNS = {
    "Population": ("Classifier", "classifier", ("classifier", 3000), ("velocity60", 60)),
    "Oracle": ("p4 (MC truth)", "truth", ("truth", 3750), ("b1", 3182)),
    "Hybrid": ("Classifier + p4", "hybrid", ("nominal", 7300), ("c2", 60)),
}
STEP_MODELS = ["pretrained", *(v[1] for v in RUNS.values()), SCRATCH["arm"]]
STYLE = {
    **FIGURE2,
    "labels": {**FIGURE2["labels"], "pretrained": "EveNet f.t.", SCRATCH["arm"]: SCRATCH["label"]},
    "colors": {**FIGURE2["colors"], SCRATCH["arm"]: SCRATCH["color"]},
}
OBS = "pt_t1"
X_METRIC = {
    "metric": "fpd", "column": "fpd_ratio", "label": "Relative FPD",
    "limits": FPD_HISTORY["ylim"], "ticks": FPD_HISTORY["yticks"],
}
LAYOUT = {
    "width_mm": PRINT["text_mm"], "row_mm": (7, 77.5, 61.5),
    "top_widths": (40, 60), "top_gap": 0.065,
    "letter_pt": PRINT["letter_pt"], "key_pt": PRINT["legend_pt"],
    "legend_style": {**STYLE["legend_style"], "columnspacing": 1.0, "handlelength": 1.22},
    # Left, bottom, right and top margins inside each export.
    "plot_margin_pt": {"a": (32, 47, 5, 9), "b": (34, 47, 6, 9), "c": (91, 30, 6, 32)},
    "trajectory_ylim": (-0.68, 6.9),
    "guide": {"color": "0.73", "lw": 0.55, "zorder": 0},
    "steps": {
        "heights": (1.07, 1), "angle": 52, "label_pt": 7.0,
        "ratio_ylim": (1.25, 2.90), "gain_ylim": (-22.5, 10),
        "ratio_tick": 0.3, "gain_tick": 4,
        "linewidth": PRINT["line_lw"], "label_offset_pt": 27,
    },
    "heatmap": {
        "training_width": 42, "rule_inset": 2, "group_gap": 10, "method_gap": 4,
        "heading_y": 6.5, "rule_y": 14, "column_y": 22.8,
        "value_pt": 7.7, "label_pt": 7.6, "scale_pt": 7.0,
        "scale_size": (94, 4.5), "scale_bottom": 20,
        "ink": "#162328", "rule": "#899696", "grid": "#FFFFFF",
        "colors": ("#D4A162", "#F3D4A9", "#FAF9F6", "#CFC9DF", "#9D90B8"),
        # The limits apply only to color. Cell labels keep the entire signed reduction.
        "blocks": [
            ("Reduction in FPD and $W_1$ (%)", ["fpd", *DIST], (-90, 90)),
            ("Median unfolded uncertainty reduction (%)", UNFOLD, (-18, 7)),
        ],
        "labels": {
            "fpd": "FPD", "nu_pt": r"$W_1(p_T^\nu)$", "nu_eta": r"$W_1(\eta^\nu)$",
            "nu_phi": r"$W_1(\phi^\nu)$", "top_mass": r"$W_1(m_t)$",
            "pt_t1": r"$p_T^{t_1}$", "pt_t2": r"$p_T^{t_2}$", "pt_tt": r"$p_T^{t\bar{t}}$",
            "y_tt": r"$y_{t\bar{t}}$", "dphi_ll": r"$|\Delta\phi_{\ell\ell}|/\pi$",
        },
    },
}
