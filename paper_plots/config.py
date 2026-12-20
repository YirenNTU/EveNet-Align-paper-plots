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
        # drawn bins: finer than the native bins (pT 2.5 GeV, eta 0.2, phi pi/16, mass 1.4 GeV)
        "plot_bins": {"nu_pt": (0.0, 150.0, 60), "nu_eta": (-4.0, 4.0, 40),
                      "nu_phi": (-3.141592653589793, 3.141592653589793, 32), "top_mass": (100.0, 240.0, 100)},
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
        # arms evaluated after the method comparison, each with its matched epoch-115 reference
        "extra_arms": {
            "scratch": {"folder": "data/ttbar/ablation/scratch-epoch271", "epoch": 271,
                        "baseline": "dgpo0", "reference_arm": "dgpo0", "column": "scratch"},
            "velocity60": {"folder": "data/ttbar/ablation/classifier-pidm-step60", "policy_step": 60,
                           "baseline": "pidm0", "reference_arm": "velocity"},
        },
        # row order; arm id in methods-comparison.csv -> method key in styles/style.py
        "rows": [
            ("scratch", "diffusion_scratch"),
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
        "width_mm": 180, "height_mm": 83,
    },
    # Reward-only ablation: the three DGPO preferences, same scorecard layout without the PIDM rows.
    "ttbar_reward_ablation": {
        "out": "ttbar/Unfolded_Uncertainty/reward_ablation_scorecard",
        "stem": "ttbar-reward-ablation-scorecard",
        "rows": [
            ("nominal", "dgpo_hybrid"),
            ("truth", "dgpo_truth"),
            ("classifier", "dgpo_classifier"),
        ],
        "height_mm": 40,
    },
    "ttbar_reward_history": {
        "out": "ttbar/Unfolded_Uncertainty/reward_ablation_history",
        "stem": "ttbar-reward-ablation-history",
        "data": "data/ttbar/reward_history_every500",
        "arms": ["nominal", "classifier", "truth"],
        "arm_labels": {"nominal": "DGPO 30/70 hybrid", "classifier": "DGPO classifier only", "truth": "DGPO truth only"},
        "linestyles": {"nominal": "-", "classifier": ":", "truth": "-."},
        "unfold_observables": ["pt_t1", "pt_t2", "pt_tt", "y_tt", "dphi_ll"],
        "dist_observables": ["nu_pt", "nu_eta", "nu_phi", "top_mass"],
        "dist_titles": {"nu_pt": r"Neutrino $p_T$", "nu_eta": r"Neutrino $\eta$", "nu_phi": r"Neutrino $\phi$",
                        "top_mass": "Top-quark mass"},
        "width_mm": 180, "height_mm": 80,
    },
    "ttbar_group_size": {
        "out": "ttbar/Unfolded_Uncertainty/group_size_k3_vs_k6",
        "stem": "ttbar-group-size-k3-vs-k6-history",
        "data": "data/ttbar/group_size",
        "arms": ["k6", "k3"],
        "arm_labels": {"k6": "DGPO hybrid, $K=6$", "k3": "DGPO hybrid, $K=3$"},
        "linestyles": {"k6": "-", "k3": "-."},
        "observables": ["pt_t1", "pt_t2", "pt_tt", "y_tt", "dphi_ll"],
        "step_stride": 500,
        "bootstrap": "bootstrap-k3-vs-k6-step6000.csv",  # paired event bootstrap at the last step
        "grid_shape": (2, 3),        # 5 panels + legend cell
        "width_mm": 180, "row_height_mm": 45,
    },
    "ttbar_unfolding_bins": {
        "out": "ttbar/Unfolded_Uncertainty/unfolding_bins_step7300",
        "stem": "ttbar-unfolded-uncertainty-per-bin",
        "data": "data/ttbar/unfolding_bins/source-table.csv",
        "evenet_renderer": str(__import__("pathlib").Path(__file__).resolve().parents[2] / "EveNet-private/downstreams/plotting/unfolding.py") if (__import__("pathlib").Path(__file__).resolve().parents[2] / "EveNet-private").exists() else "/Users/yirenwu/EveNet-private/downstreams/plotting/unfolding.py",
        "dgpo_label": "DGPO 30/70 hybrid",
        # published nu2-Flows reference (same simulated sample; user 2026-12-18)
        "nu2flows": {"data": "data/ttbar/nu2flows_published/table-v-relative-uncertainty.csv", "method": "nu2-flows",
                     "label": r"$\nu^2$-Flows (published)"},
        "observables": ["pt_t1", "pt_tt", "y_tt", "dphi_ll"],
        "mtt_labels": [r"$m_{t\bar t}<400$ GeV", r"$400$–$500$ GeV", r"$500$–$800$ GeV", r"$m_{t\bar t}\geq 800$ GeV"],
        "xlabels": {"pt_t1": (r"Leading top $p_T$ [GeV]", ["<75", "75–125", "125–175", "≥175"]),
                    "pt_tt": (r"$p_T^{t\bar t}$ [GeV]", ["<70", "70–140", "140–200", "≥200"]),
                    "y_tt": (r"$y_{t\bar t}$", ["<−1", "−1–0", "0–1", "≥1"]),
                    "dphi_ll": (r"$|\Delta\phi(\ell^+,\ell^-)|/\pi$", ["0–0.25", "0.25–0.5", "0.5–0.75", "0.75–1"])},
        "width_mm": 180, "height_mm": 84,
    },
    "ttbar_unfolding_stress": {
        "out": "ttbar/Unfolded_Uncertainty/mtt_stress_bias_step7300",
        "stem": "ttbar-unfolding-bias-mtt-stress",
        "per_bin": "data/ttbar/unfolding_stress/per-bin.csv",
        "summary": "data/ttbar/unfolding_stress/summary.csv",
        "provenance": "data/ttbar/unfolding_stress/provenance.json",
        "baseline_branch": "pretrain", "model_branch": "step7300",
        "scenarios": ["none", "m_tt_linear", "m_tt_bump"],
        "observables": ["pt_t1", "pt_t2", "pt_tt", "y_tt", "dphi_ll"],
        "width_mm": 180, "height_mm": 80,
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
        "dgpo_label": "DGPO 30/70 hybrid",                # tau DGPO arm display name
        "unit": "mrad",                      # "rad" or "mrad" on the x axis
        "ratio_ylim": (0.75, 1.25),
        "log_y": False,
        "width_mm": 180, "height_mm": 100,
    },
    "tau_history": {
        "out": "Ztautau/Spin_Correlation/training_history_every500",
        "data": "data/ztautau/history/training-history-all.csv",
        "step_stride": 500,
        "include_last": True,
        "method": "dgpo_hybrid",
        "dgpo_label": "DGPO 30/70 hybrid",
        "grids": True,       # 2x3 polarization grid, 3x3 spin-correlation grid, 2-panel concurrence
        "singles": True,     # also one 88 mm PNG per coefficient
        "share_y": True,     # one y range within each grid
        "grid_width_mm": 180, "grid_row_height_mm": 33,
        "single_width_mm": 88, "single_height_mm": 58,
    },
}

# The reward-only scorecard inherits every other setting from the full method comparison.
FIGURES["ttbar_reward_ablation"] = {**FIGURES["ttbar_ablation"], **FIGURES["ttbar_reward_ablation"]}
FIGURES["ttbar_reward_ablation"].pop("extra_arms", None)

# ------------------------------------------------------------------ synthetic toy (toy v9, 2026-12-10)
# Overlaid lines; Okabe-Ito colors (see "colors" below); axes in the
# EveNet_Result_Plot look (styles/result_plot.py). Drawn on a large canvas and scaled down in LaTeX.
_TOY_COMMON = {
    "arms": ["classifier", "truth", "hybrid"],
    "arm_method": {"target": "mc", "pretrained": "pretrained", "classifier": "dgpo_classifier",
                   "truth": "dgpo_truth", "hybrid": "dgpo_hybrid"},
    # as few words on the plot as possible: "DGPO", panel meaning and settings go in the caption
    # user's names (2026-12-10), by the information each preference uses: distribution-level (classifier term
    # only), event-level (oracle term only, matched simulation truth), combined (both); "preference", "DGPO" and
    # lambda_phys are given in the caption
    "labels": {"target": "Target distribution", "pretrained": "Pretrained model", "classifier": "Distribution-level",
               "truth": "Event-level", "hybrid": "Combined"},
    "linestyles": {"target": "--", "pretrained": "-", "classifier": "-", "truth": "-", "hybrid": "-"},
    # Okabe-Ito hues at full strength (user, 2026-12-10: event-level and combined were too close as two blues).
    # Checked under simulated deutan/protan/tritan (CAM02-UCS): event-level vs combined >= 49; weakest pair
    # pretrained vs distribution-level 21 (deutan) with the lighter grey.
    "colors": {"target": "#000000", "pretrained": "#BBBBBB", "classifier": "#009E73", "truth": "#D55E00",
               "hybrid": "#0072B2"},
    "line_lw": 2.0, "target_lw": 2.2,
}
FIGURES["toy_conditional_width"] = {
    **_TOY_COMMON,
    "out": "toy/conditional_width",
    "stem": "toy-conditional-width",
    # per-event offsets (prepare/export_toy_v9_events.py): any range and bin width; the paper uses (-4, 4) and 0.2 w.
    # Remove "events" to fall back to the frozen 80-bin histograms in "data" (then only "rebin" applies).
    "events": "data/toy/v9/conditional-events.npz",
    "range": (-4.0, 4.0),      # offset from the nearer solution, in units of w
    "bin_width": 0.2,
    "data": "data/toy/v9/conditional-width.npz",
    "npz_key": {"target": "target", "pretrained": "pretrained", "classifier": "classifier_only",
                "truth": "truth_only", "hybrid": "hybrid"},
    "arms": ["pretrained", "classifier", "truth", "hybrid"],
    "rebin": 2,                # fallback only: saved bins are 0.1 w; drawn at 0.2 w
    "xlabel": r"Offset from nearest solution / $w$",
    "fig_in": (15.0, 5.6),     # printed at 180 mm (about 0.47x)
}
FIGURES["toy_normalized_conditional"] = {
    **FIGURES["toy_conditional_width"],      # same data, arms, binning and colors; one axis instead of two panels
    "out": "toy/normalized_conditional",
    "stem": "toy-normalized-conditional",
    "gap": 4.0,                # solutions drawn at -4 w and +4 w (as mirror_v5_normalized_conditional.py); keep >= range
}
FIGURES["toy_unfolded_per_bin"] = {
    **_TOY_COMMON,
    "out": "toy/unfolded_uncertainty_per_bin",
    "stem": "toy-unfolded-uncertainty-per-bin",
    "data": "data/toy/v9/poi-toys-summary.json",
    "summary_key": {"target": "perfect", "pretrained": "S1", "classifier": "classifier_only",
                    "truth": "oracle_only", "hybrid": "oracle30"},
    "edges": [-1.0, -0.5, 0.0, 0.5, 1.0],
    "fig_in": (7.5, 7.4),      # printed at 88 mm (about 0.46x)
}
# ttbar FPD of the three DGPO preferences every 500 updates (user 2026-12-18); same FPD as the paper table.
FIGURES["ttbar_fpd_history"] = {
    "out": "ttbar/fpd_history",
    "stem": "ttbar-fpd-history",
    "data": "data/ttbar/fpd_history",
    "stride": 500,
    "arms": ["classifier", "hybrid", "truth"],
    "method_key": {"hybrid": "dgpo_hybrid", "classifier": "dgpo_classifier", "truth": "dgpo_truth"},
    "late_from": 6000,         # the range the paper uses to choose the hybrid checkpoint
    "ylim": (0.1, 10.0),
    "yticks": [0.1, 0.2, 0.5, 1, 2, 5, 10],
    "fig_in": (9.0, 6.4),      # printed at 88 mm
}
# fresh-event coverage test (protocol "Toy v9 coverage test with fresh events and response uncertainty", read
# 2026-12-10); same models and palette as the toy figures above, exact posterior drawn in the target color.
FIGURES["toy_coverage"] = {
    **_TOY_COMMON,
    "out": "toy/coverage",
    "stem": "toy-coverage",
    "data_dir": "data/toy/v9/coverage",
    "coverage_key": {"target": "perfect", "pretrained": "S1", "classifier": "classifier_only",
                     "truth": "oracle_only", "hybrid": "oracle30"},
    "rows": ["target", "pretrained", "classifier", "truth", "hybrid"],
    "xis": [0.3, 0.5, 0.7],
    "markers": {"0.3": "o", "0.5": "s", "0.7": "D"},
    "xlim": (0.62, 0.76),
    "fig_in": (9.5, 6.8),      # printed at 88 mm
}

# Full-width inference figure. Reuse the original event binning and coverage definitions.
FIGURES["toy_preferences"] = {
    **FIGURES["toy_normalized_conditional"],
    "out": "toy/preferences",
    "stem": "toy-preferences",
    "coverage": FIGURES["toy_coverage"],
    "metrics": "data/toy/v9/preference-metrics.csv",
    "summary": FIGURES["toy_unfolded_per_bin"]["data"],
    "evaluation": "data/toy/v9/eval-step15000.json",
    "wasserstein": "data/toy/v9/w1-cos-omega.json",
    "step": 15000,
    "nominal_xi": 0.5,
    "bootstrap": {"draws": 5000, "seed": 1451},
    "labels": {"target": "Exact posterior", "pretrained": "Pretrained", "classifier": "Population only",
               "truth": "Oracle only", "hybrid": "Hybrid"},
    "colors": {**_TOY_COMMON["colors"], "pretrained": "#797979", "classifier": "#008669"},
    "typography": {"axes.labelsize": 8.5, "legend.fontsize": 7.6, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                   "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": 0.7,
                   "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                   "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
                   "xtick.major.pad": 2.8, "ytick.major.pad": 2.8, "axes.labelpad": 3.0},
    "precision_limits": (26, 45),
    "injection_markers": {0.3: "o", 0.5: "s", 0.7: "^"},
    # Metric, axis label, display multiplier, limits, major tick interval.
    "diagnostics": [
        ("bias", r"Bias [$10^{-3}$]", 1000, (-5.5, 14.5), 4),
        ("pull_mean", "Pull mean", 1, (-0.095, 0.35), 0.1),
        ("pull_width", "Pull width", 1, (0.865, 1.075), 0.05),
        ("coverage", "Coverage [%]", 100, (62, 75.5), 4),
    ],
    "primary": "C",
    # Axes bounds are (left, bottom, width, height) in figure fractions.
    "layouts": {
        "A": {
            "size_mm": (179.25, 129), "distribution": "grid",
            "a": (0.071, 0.574, 0.43, 0.36), "b": (0.662, 0.574, 0.325, 0.36),
            "c": (0.135, 0.087, 0.852, 0.355),
            "letter_x": (0.006, 0.525, 0.006),
        },
        "B": {
            "size_mm": (179.25, 161), "distribution": "overlay", "column_pt": 57,
            "a": (0.071, 0.712, 0.916, 0.234), "b": (0.135, 0.423, 0.852, 0.186),
            "c": (0.135, 0.07, 0.852, 0.254),
            "letter_x": (0.006, 0.006, 0.006),
        },
        "C": {
            "size_mm": (179.25, 139), "distribution": "rows", "column_pt": 50,
            "a": (0.168, 0.551, 0.353, 0.402), "b": (0.521, 0.551, 0.466, 0.402),
            "c": (0.135, 0.081, 0.852, 0.339),
            "letter_x": (0.006, 0.527, 0.006),
        },
    },
}

# ------------------------------------------------------------------ Z->tautau polarized bias test (2026-12-10)
# User 2026-12-10: replaces the ttbar m_tt stress test in the paper; the 10-bin signed cos(theta_k) shape is the
# main bias evidence, the fitted B_k / C_kk a table. Paper palette: MC reference black dashed, pretrained grey,
# DGPO (combined preference) blue, as in the toy figures.
FIGURES["ztautau_polarized_bias"] = {
    "out": "ztautau/polarized_bias",
    "stem": "ztautau-polarized-bias",
    "data": "data/ztautau/polarized-bias/ratios.csv",
    # user 2026-12-10: MC truth and the models must use the same events (an earlier bug took the truth from a
    # different, partly non-preselected population). "overlap" = events passing the truth selection and every
    # model's analysis selection, from the same preselected prediction inputs; the SM denominator likewise.
    "selection": "overlap",
    "curves": {"target": "MC truth", "pretrained": "Pretrain epoch 287", "hybrid": "Combined DGPO step 17000"},
    "labels": {"target": "Truth", "pretrained": "Pretrained model", "hybrid": "DGPO"},
    "colors": {"target": "#000000", "pretrained": "#BBBBBB", "hybrid": "#0072B2"},
    "linestyles": {"target": "--", "pretrained": "-", "hybrid": "-"},
    "line_lw": 2.0, "target_lw": 2.2,
    "groups": ["hadronic", "leptonic"],
    "samples": ["plus", "minus", "half"],
    "ylim": (0.4, 1.7),
    "xlabel": r"Signed $\cos\theta_k$",
    "ylabel": "Polarized / nominal (normalized shapes)",
    # user 2026-12-10: "fig 8 要清楚一點": label the panels on the figure itself
    "sample_titles": {"plus": r"$P=+1$", "minus": r"$P=-1$", "half": r"$P=0.5$"},
    "group_titles": {"hadronic": r"Hadronic $\tau$ ($\pi$, $\rho$)", "leptonic": r"Leptonic $\tau$ ($e$, $\mu$)"},
    "fig_in": (15.0, 9.0),     # printed at 180 mm
}

# user 2026-12-10: the paper uses the latest (frozen 2026-12-08) bias study, direct shapes vs truth, same events.
FIGURES["ztautau_polarization_shapes"] = {
    "out": "ztautau/polarization_shapes",
    "stem": "ztautau-polarization-shapes",
    "data": "data/ztautau/polarization-bias/shapes.csv",
    # "overlap" = the paper figure (Fig. ztautau_bias, Overleaf 2026-12-10): truth and both models on the same events,
    # those passing the truth selection and every model's analysis selection. "no-cuts" (all preselected events, no cut
    # on model outputs) and "individual-cuts" are also in shapes.csv.
    "selection": "overlap",
    "curves": {"target": "MC truth", "pretrained": "Pretrain epoch 287", "hybrid": "Combined DGPO step 17000"},
    "labels": {"target": "Truth", "pretrained": "Pretrained model", "hybrid": "DGPO"},
    "colors": {"target": "#000000", "pretrained": "#BBBBBB", "hybrid": "#0072B2"},
    "linestyles": {"target": "--", "pretrained": "-", "hybrid": "-"},
    "line_lw": 2.2, "target_lw": 2.4,
    "groups": ["hadronic", "leptonic"],
    "samples": ["sm", "plus", "minus", "half"],
    "sample_titles": {"sm": "Nominal", "plus": r"$P=+1$", "minus": r"$P=-1$", "half": r"$P=0.5$"},
    "group_titles": {"hadronic": r"Hadronic $\tau$ ($\pi$, $\rho$)", "leptonic": r"Leptonic $\tau$ ($e$, $\mu$)"},
    "ylim": (2.0, 18.0),
    "xlabel": r"Signed $\cos\theta_k$",
    "ylabel": "Legs per bin (%)",
    "fig_in": (18.0, 8.8),
}

