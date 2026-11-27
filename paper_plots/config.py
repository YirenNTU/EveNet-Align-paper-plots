"""Per-figure settings. Edit this file to change what a figure shows or how it looks.

Each entry is read by the matching module in figures/. Sizes are in mm at final print size.
`out` is the folder (under --output) that receives the PNG, its source table and CAPTION.md;
the folder layout mirrors EveNet-Align/Paper_Figures.
"""
from styles.theme import PlotStyle

BASE_STYLE = PlotStyle(base_font_size=7.5, line_width=1.2, dpi=600)

FIGURES = {
    # ------------------------------------------------------------------ ttbar
    "ttbar_history": {
        "out": "ttbar/Unfolded_Uncertainty/training_history_every500",
        "data": "data/ttbar/history/ttbar-per-bin-history.csv",
        "summary": "data/ttbar/history/ttbar-history.csv",     # used only to reconcile medians
        "observables": ["pt_t1", "pt_t2", "pt_tt", "y_tt", "dphi_ll"],
        "step_stride": 500,          # plot every 500 policy steps ...
        "include_last": True,        # ... plus the latest evaluated checkpoint (8150)
        "method": "dgpo_hybrid",
        "width_mm": 88, "height_mm": 58,
        "share_y": True,             # same y range for all observables
        "y_lim": None,               # e.g. (-0.5, 6) to fix it by hand
        "show_legend": True,
        "grid": True,                # also all observables as small panels in one figure (-grid.png)
        "grid_shape": (2, 3),        # 5 panels + legend cell
        "grid_width_mm": 180, "grid_row_height_mm": 45,
    },
    "ttbar_distributions": {
        "out": "ttbar/distribution/pretrained_vs_dgpo_step7300",
        "data": "data/ttbar/distributions/ttbar-distribution-events.npz",
        "check_counts": "data/ttbar/ablation/distribution-histograms.csv",  # native-bin counts to reconcile
        "arms": ["pretrained", "dgpo"],                 # keys inside the npz
        "arm_method": {"pretrained": "pretrained", "dgpo": "dgpo_hybrid"},
        "dgpo_step": 7300,
        # native nu2flow / tt2l_two_model_unfolding bins (plot_distributions defaults)
        "bins": {"nu_pt": (0.0, 150.0, 30), "nu_eta": (-4.0, 4.0, 20),
                 "nu_phi": (-3.141592653589793, 3.141592653589793, 16), "top_mass": (100.0, 240.0, 50)},
        "title": "K=1, DDIM 20 | {events:,} events",
        "width_mm": 180, "height_mm": 120,
    },
    "ttbar_ablation": {
        "out": "ttbar/Unfolded_Uncertainty/method_comparison_scorecard",
        "data": "data/ttbar/ablation/methods-comparison.csv",
        "per_bin": "data/ttbar/ablation/unfolded-by-bin.csv",
        "mae": "data/ttbar/ablation/event-mae.csv",    # written by prepare/export_ttbar_mae.py
        "jetnet_fpd": "data/ttbar/ablation/jetnet-fpd.csv",
        # "jetnet": JetNet 1/N -> 0 extrapolated FPD | "full": full-sample Gaussian Frechet distance with paired
        # bootstrap intervals (needs fpd_full for every arm: prepare/fetch_ttbar_caches.sh + prepare/compute_fpd.py)
        "fpd": "full",
        "fpd_full": "data/ttbar/ablation/fpd-full-validation.csv",   # or fpd-full-bootstrap.csv from prepare/compute_fpd.py
        # arms evaluated after the method comparison, each in its own folder (same pidm0 reference)
        "extra_arms": {
            "velocity60": {"folder": "data/ttbar/ablation/classifier-pidm-step60", "policy_step": 60,
                           "baseline": "pidm0", "reference_arm": "velocity"},
        },
        # row order; arm id in methods-comparison.csv -> method key in styles/style.py
        "rows": [
            ("nominal", "dgpo_hybrid"),
            ("truth", "dgpo_truth"),
            ("classifier", "dgpo_classifier"),
            ("b1", "pidm_p4"),
            ("velocity60", "pidm_classifier"),   # step 60; "velocity" = step 38
            ("c2", "pidm_hybrid"),               # step 60; "c2_common" = step 38
        ],
        # "w1" (paper choice: marginal shape vs MC) | "mae" (needs event-mae.csv) | "auto"
        "distribution_metric": "w1",
        "unfold_observables": ["pt_t1", "pt_t2", "pt_tt", "y_tt", "dphi_ll"],
        "color_cap": {"distribution": 100.0, "unfolding": 6.0},   # |value| that saturates the color
        "width_mm": 180, "height_mm": 72,
    },
    "ttbar_unfolding_tilts": {
        "out": "ttbar/Unfolded_Uncertainty/mtt_tilt_stress_step7300",
        "stem": "ttbar-unfolded-uncertainty-mtt-tilts",
        "per_bin": "data/ttbar/unfolding_tilts/per-bin.csv",       # copy of step7300-unfolding-mtt-tilt-stress-run-02
        "summary": "data/ttbar/unfolding_tilts/summary.csv",
        "provenance": "data/ttbar/unfolding_tilts/provenance.json",
        "baseline_branch": "pretrain", "model_branch": "step7300",
        "stresses": ["m_tt_tilt_up15", "m_tt_tilt_down15", "m_tt_tilt_up30", "m_tt_exp_soft", "m_tt_quadratic"],
        "stress_labels": {"m_tt_tilt_up15": "Harder, linear 15%", "m_tt_tilt_down15": "Softer, linear 15%",
                          "m_tt_tilt_up30": "Harder, linear 30%", "m_tt_exp_soft": "Softer, exponential",
                          "m_tt_quadratic": "Both tails, quadratic",
                          "m_tt_linear": "Harder, linear 15%", "m_tt_bump": "Bump at 600 GeV"},
        # short names next to the drawn weight shapes in the key (the caption gives the definitions)
        "key_labels": {"none": "Unstressed", "m_tt_tilt_up15": "Harder 15%", "m_tt_tilt_down15": "Softer 15%",
                       "m_tt_tilt_up30": "Harder 30%", "m_tt_exp_soft": "Softer, exp.",
                       "m_tt_quadratic": "Both tails"},
        "observables": ["pt_t1", "pt_t2", "pt_tt", "y_tt", "dphi_ll"],
        "width_mm": 88, "height_mm": 68,
    },
    # ------------------------------------------------------------------ Ztautau
    "tau_offsets": {
        "out": "Ztautau/distribution/angular_offsets_pretrained_vs_dgpo",
        "data": "data/ztautau/offsets/histograms.npz",
        "w1": "data/ztautau/offsets/source-table.csv",
        "arms": {"epoch287": "pretrained", "step17000": "dgpo_hybrid"},
        "dgpo_label": "DGPO",                # tau DGPO arm display name
        "unit": "mrad",                      # "rad" or "mrad" on the x axis
        "ratio_ylim": (0.75, 1.25),
        "log_y": False,
        "width_mm": 180, "height_mm": 118,
    },
    "tau_history": {
        "out": "Ztautau/Spin_Correlation/training_history_every500",
        "data": "data/ztautau/history/training-history-all.csv",
        "step_stride": 500,
        "include_last": True,
        "method": "dgpo_hybrid",
        "dgpo_label": "DGPO",
        "grids": True,       # 2x3 polarization grid, 3x3 spin-correlation grid, 2-panel concurrence
        "singles": True,     # also one 88 mm PNG per coefficient
        "share_y": True,     # one y range within each grid
        "grid_width_mm": 180, "grid_row_height_mm": 40,
        "single_width_mm": 88, "single_height_mm": 58,
    },
}
