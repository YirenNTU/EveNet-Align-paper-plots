"""ttbar: does DGPO change the unfolding bias when the true m_tt spectrum differs from the response?

Left: per-bin unfolding bias of DGPO against the pretrained model, both in units of the pretrained
Hunfold(2) sigma, for unstressed and two m_tt-stressed pseudo-data. Points on the diagonal mean the
same bias. Right: median over the 16 joint bins of the per-bin uncertainty reduction
100 [1 - sigma(DGPO) / sigma(pretrained)] in the same pseudo-data.

Inputs: scripts/stress_ttbar_unfolding_bias.py outputs (ml_pipeline), copied to data/ttbar/unfolding_stress.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.common import figsize, repo_path, savefig, sha256, signed, write_outputs
from styles.style import BASE_COLORS, METHOD_COLORS, TTBAR_UNFOLD_SHORT

SCENARIO_STYLE = {
    "none": dict(color=BASE_COLORS["black"], marker="o", label="Unstressed"),
    "m_tt_linear": dict(color=BASE_COLORS["orange"], marker="s", label=r"$m_{t\bar t}$ tilt $\pm$15%"),
    "m_tt_bump": dict(color=BASE_COLORS["green"], marker="^", label=r"$m_{t\bar t}$ bump at 600 GeV"),
}


def load(cfg):
    pb = pd.read_csv(repo_path(cfg["per_bin"]))
    summ = pd.read_csv(repo_path(cfg["summary"]))
    prov = json.loads(repo_path(cfg["provenance"]).read_text())
    R = int(prov["replicas"])
    base, model = cfg["baseline_branch"], cfg["model_branch"]
    assert prov["baseline"] == base and model in prov["arms"]
    assert (pb.groupby(["scenario", "branch", "observable"]).size() == 16).all()

    # reconcile the saved summary from the per-bin table
    for (sc, br, ob), g in pb.groupby(["scenario", "branch", "observable"]):
        row = summ[(summ.scenario == sc) & (summ.branch == br) & (summ.observable == ob)].iloc[0]
        np.testing.assert_allclose(np.median(np.abs(g.mean_bias) / g.mean_sigma),
                                   row.median_abs_bias_over_sigma, rtol=1e-12)

    key = ["scenario", "observable", "bin"]
    p = pb[pb.branch == base].set_index(key)
    m = pb[pb.branch == model].set_index(key)
    bias = pd.DataFrame({
        "pretrained_bias_over_sigma": p.mean_bias / p.mean_sigma,
        "dgpo_bias_over_pretrained_sigma": m.mean_bias / p.mean_sigma,
        "pretrained_se": p.sd_bias / np.sqrt(R) / p.mean_sigma,
        "dgpo_se": m.sd_bias / np.sqrt(R) / p.mean_sigma,
        "pretrained_rel_bias_pct": 100 * p.mean_bias / p.expected_truth,
        "dgpo_rel_bias_pct": 100 * m.mean_bias / m.expected_truth,
        "pretrained_sigma": p.mean_sigma, "dgpo_sigma": m.mean_sigma,
        "reduction_pct": 100 * (1 - m.mean_sigma / p.mean_sigma),
    }).reset_index()
    bias["mass_bin"], bias["observable_bin"] = bias["bin"] // 4, bias["bin"] % 4

    red = bias.groupby(["scenario", "observable"]).agg(
        median_reduction_pct=("reduction_pct", "median"),
        bins_reduced=("reduction_pct", lambda r: int((r > 0).sum()))).reset_index()
    chk = red.merge(summ[summ.branch == model], on=["scenario", "observable"])
    np.testing.assert_allclose(chk.median_reduction_pct, chk.median_sigma_reduction_vs_pretrain_pct, rtol=1e-10)
    chg = summ[(summ.branch == model)].set_index(["scenario", "observable"])["median_abs_bias_change_over_pretrain_sigma"]
    return bias, red, chg, prov


def make(cfg, style, out_root, formats):
    bias, red, chg, prov = load(cfg)
    scenarios, obs_order = cfg["scenarios"], cfg["observables"]
    out = out_root / cfg["out"]
    written = []
    with style.context():
        fig = plt.figure(figsize=figsize(cfg["width_mm"], cfg["height_mm"]))
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], wspace=0.22, left=0.07, right=0.985,
                              bottom=0.17, top=0.80)
        ax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

        # ---- left: per-bin bias, DGPO vs pretrained
        vals = bias[["pretrained_bias_over_sigma", "dgpo_bias_over_pretrained_sigma"]].to_numpy()
        lo, hi = np.floor(vals.min()) - 0.5, np.ceil(vals.max()) + 0.5
        ax.plot([lo, hi], [lo, hi], ls="--", color="black", lw=0.8, zorder=1)
        ax.axhline(0, color="0.85", lw=0.5, zorder=0); ax.axvline(0, color="0.85", lw=0.5, zorder=0)
        for sc in scenarios:
            d, st = bias[bias.scenario == sc], SCENARIO_STYLE[sc]
            ax.errorbar(d.pretrained_bias_over_sigma, d.dgpo_bias_over_pretrained_sigma,
                        xerr=d.pretrained_se, yerr=d.dgpo_se, fmt="none", ecolor=st["color"],
                        elinewidth=0.6, zorder=2)
            ax.scatter(d.pretrained_bias_over_sigma, d.dgpo_bias_over_pretrained_sigma, s=14,
                       marker=st["marker"], facecolor="none" if sc == "none" else st["color"],
                       edgecolor=st["color"], linewidth=0.7, zorder=3)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_xlabel(r"Pretrained bias / $\sigma_{\rm pretrained}$")
        ax.set_ylabel(r"DGPO bias / $\sigma_{\rm pretrained}$")
        ax.set_title("Unfolding bias per bin", loc="left")

        # ---- right: median uncertainty reduction under each pseudo-data
        offs = dict(zip(scenarios, np.linspace(-0.22, 0.22, len(scenarios))))
        for i, ob in enumerate(obs_order):
            for sc in scenarios:
                v = red[(red.scenario == sc) & (red.observable == ob)].median_reduction_pct.item()
                st = SCENARIO_STYLE[sc]
                bx.scatter(v, i + offs[sc], s=16, marker=st["marker"], linewidth=0.7,
                           facecolor="none" if sc == "none" else st["color"], edgecolor=st["color"], zorder=3)
        bx.set_yticks(range(len(obs_order)), [TTBAR_UNFOLD_SHORT[o] for o in obs_order])
        bx.set_ylim(len(obs_order) - 0.5, -0.5)
        bx.set_xlim(0, np.ceil(red.median_reduction_pct.max() + 0.5))
        bx.axvline(0, color="black", lw=0.6)
        for i in range(len(obs_order)):
            bx.axhline(i, color="0.92", lw=0.5, zorder=0)
        bx.set_xlabel(r"Median uncertainty reduction vs pretrained (%)")
        bx.set_title("Unfolded uncertainty reduction", loc="left")

        handles = [Line2D([], [], ls="none", marker=SCENARIO_STYLE[s]["marker"], markersize=4.5,
                          markerfacecolor="none" if s == "none" else SCENARIO_STYLE[s]["color"],
                          markeredgecolor=SCENARIO_STYLE[s]["color"], label=SCENARIO_STYLE[s]["label"] + " pseudo-data"
                          if s == "none" else SCENARIO_STYLE[s]["label"]) for s in scenarios]
        handles.append(Line2D([], [], ls="--", color="black", lw=0.8, label="Equal bias"))
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0),
                   handletextpad=0.3, columnspacing=1.3)
        written += savefig(fig, out, cfg["stem"], formats)
        plt.close(fig)

    stress = [s for s in scenarios if s != "none"]
    c = chg.loc[stress]
    rs = red[red.scenario.isin(stress)].median_reduction_pct
    st = bias[bias.scenario.isin(stress)]
    worst = st.loc[st.pretrained_rel_bias_pct.abs().idxmax()]
    caption = f"""
# ttbar unfolding bias under an m_tt stress

Question: does DGPO change the unfolding bias when the true m_tt spectrum differs from the response sample?

Caption: DGPO leaves the per-bin unfolding bias unchanged and keeps its uncertainty reduction when the parton-level
m_tt spectrum of the pseudo-data is distorted. Left: bias of each of the 16 joint (m_tt, X) bins for the five
observables, DGPO against the pretrained model, both divided by the pretrained unfolded uncertainty; the dashed
line marks equal bias. Right: median over the 16 bins of 100 [1 - sigma(DGPO)/sigma(pretrained)].
Pseudo-data: {prov['replicas']:,} replicas of {prov['events']:,} events drawn with replacement from the selected MG5
ttbar validation sample, each event drawn with a frequency set by its parton-level m_tt (unstressed: uniform; tilt:
linear from 0.85 at 300 GeV to 1.15 at 1000 GeV, flat outside; bump: +50% Gaussian at 600 GeV, width 50 GeV). Each
replica is unfolded with the unstressed response of the full sample (native nu2flow RooUnfoldSvd, kreg = 7,
Hunfold(2), absolute wrapped dilepton Delta phi / pi) and compared with its own parton-level truth. Bias is the
mean over replicas of unfolded minus true counts; error bars are +/-1 standard error over replicas (mostly smaller
than the markers). sigma is the Hunfold(2) covariance-propagated statistical uncertainty of the measured counts,
averaged over replicas; response-MC statistics are not included and the reductions carry no interval.
DGPO is policy step 7,300; pretrained is the matched epoch-115 draw (raw K = 1, DDIM 20). Under the two stresses
the median change in |bias| is between {signed(c.min(), 3)} and {signed(c.max(), 3)} pretrained sigma per
observable, and the median uncertainty reduction stays at {rs.min():.1f}-{rs.max():.1f}%.
The bias itself comes from the SVD regularization toward the response truth and is shared by both models and by the
MC-neutrino reference; it is largest in the m_tt > 800 GeV row ({worst.pretrained_rel_bias_pct:+.1f}% of the true
count for the pretrained model in the worst bin). Response and pseudo-data share events, so this tests
regularization bias, not independent-sample closure.
"""
    tab = bias.merge(red, on=["scenario", "observable"])
    write_outputs(out, tables={"source-table.csv": tab}, caption=caption, provenance={
        "inputs": {cfg[k]: sha256(repo_path(cfg[k])) for k in ("per_bin", "summary", "provenance")},
        "producer": "ml_pipeline/scripts/stress_ttbar_unfolding_bias.py",
        "producer_run": prov,
        "command": "python plot.py --only ttbar_unfolding_stress --output ../Paper_Figures",
    })
    return written
