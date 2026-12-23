"""Data choices and physical layout of the ttbar figure."""
from config import FIGURES
from figure2_config import FIGURE2, PRINT

HISTORY = FIGURES["ttbar_reward_history"]
FPD_HISTORY = FIGURES["ttbar_fpd_history"]
SPLIT = FIGURES["ttbar_method_split"]
BINS = FIGURES["ttbar_unfolding_bins"]
DIST = HISTORY["dist_observables"]
UNFOLD = HISTORY["unfold_observables"]
METRICS = ["fpd", *DIST, *UNFOLD]
TRAINING = ("DGPO", "PIDM")
SCRATCH = {"arm": "scratch", "label": "Scratch", "guidance": "—"}
# Manuscript information source, color key, DGPO arm and PIDM arm. Read steps from the locks.
RUNS = {
    "Population": ("Classifier", "classifier", "classifier", "velocity"),
    "Oracle": ("p4 (MC truth)", "truth", "truth", "b1"),
    "Combined": ("Classifier + p4", "hybrid", "nominal", "c2"),
}
STYLE = {**FIGURE2, "labels": {**FIGURE2["labels"], "pretrained": "EveNet f.t."}}
STEP_LABELS = {
    "pretrained": STYLE["labels"]["pretrained"],
    **{spec[1]: f"DGPO ({guidance.lower()} reward)" for guidance, spec in RUNS.items()},
}
OBS = "pt_t1"
X_METRIC = {
    "metric": "fpd", "column": "fpd_ratio", "label": "Relative FPD",
    "limits": (0.2, 11), "ticks": [0.2, 0.5, 1, 2, 5, 10],
}
LAYOUT = {
    "width_mm": PRINT["text_mm"], "row_mm": (7, 80, 61.5),
    "top_widths": (40, 60), "top_gap": 0.065,
    "letter_pt": PRINT["letter_pt"], "key_pt": PRINT["legend_pt"],
    # Left, bottom, right and top margins inside each export.
    "plot_margin_pt": {"a": (32, 47, 5, 16), "b": (34, 47, 6, 16), "c": (91, 30, 6, 32)},
    "subsets": {"a": "Selection (30%)", "b": "Evaluation (70%)", "c": "Evaluation (70%)"},
    "after_selection_alpha": 0.48,
    "trajectory_ylim": (-1.5, 6.9), "display_stride": 500,
    "guide": {"color": "0.73", "lw": 0.55, "zorder": 0},
    "steps": {
        "heights": (1.64, 1), "angle": 52, "label_pt": 7.0,
        "ratio_ylim": (1.32, 2.36), "gain_ylim": (-1.1, 7),
        "ratio_tick": 0.2, "gain_tick": 2,
        "linewidth": PRINT["line_lw"], "label_offset_pt": 25.5,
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
