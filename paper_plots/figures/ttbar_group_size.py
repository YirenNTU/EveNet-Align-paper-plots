"""ttbar: does a smaller DGPO group (K = 3) reduce the unfolded uncertainty as well as K = 6?

Five panels, one per unfolded observable: median over the 16 joint (m_tt, X) bins of 100 [1 - sigma(step)/sigma(step 0)]
for K = 3 and K = 6, every 500 policy updates. Both runs start from the same step-0 draw.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.common import clean_ticks, figsize, padded_limits, repo_path, savefig, sha256, write_outputs, zero_line
from styles.style import METHOD_COLORS, METHOD_PRETTY, TTBAR_UNFOLD_LABELS


def load(cfg):
    root = repo_path(cfg["data"])
    pb = pd.read_csv(root / "per-bin.csv")
    prov = json.loads((root / "provenance.json").read_text())
    assert prov["inputs"]["k30"]["candidates_sha256"] == prov["inputs"]["k60"]["candidates_sha256"], "step-0 draws differ"
    # recompute every per-bin reduction from the saved sigmas, then take the median
    base = pb[pb.step == 0].set_index(["arm", "observable", "bin"])["sigma"]
    np.testing.assert_allclose(base.loc["k3"].values, base.loc["k6"].values, rtol=1e-12)
    pb["recomputed"] = 100 * (1 - pb.sigma / pb.baseline_sigma)
    np.testing.assert_allclose(pb.recomputed, pb.reduction_pct, atol=1e-9)
    assert (pb.groupby(["arm", "observable", "step"]).size() == 16).all()
    pb = pb[pb.step % cfg["step_stride"] == 0]
    med = (pb.groupby(["arm", "observable", "step"])
             .agg(median_reduction_pct=("recomputed", "median"), bins_improved=("recomputed", lambda r: int((r > 0).sum())))
             .reset_index())
    return med[med.observable.isin(cfg["observables"])], prov


def make(cfg, style, out_root, formats):
    med, prov = load(cfg)
    out = out_root / cfg["out"]
    obs, arms = cfg["observables"], cfg["arms"]
    color = METHOD_COLORS["dgpo_hybrid"]
    nrow, ncol = cfg["grid_shape"]
    with style.context():
        fig, axes = plt.subplots(nrow, ncol, sharex=True, sharey=True, layout="constrained",
                                 figsize=figsize(cfg["width_mm"], cfg["row_height_mm"] * nrow))
        axes = np.ravel(axes)
        ylim = padded_limits(med.median_reduction_pct)
        for ax, o in zip(axes, obs):
            zero_line(ax)
            for a in arms:
                t = med[(med.arm == a) & (med.observable == o)].sort_values("step")
                ax.plot(t.step / 1000, t.median_reduction_pct, color=color, ls=cfg["linestyles"][a])
            ax.set_xlim(0, med.step.max() / 1000)
            ax.set_ylim(*ylim)
            ax.set_title(TTBAR_UNFOLD_LABELS[o])
            clean_ticks(ax)
        for i, ax in enumerate(axes):
            if i >= len(obs):
                ax.axis("off")
            if i % ncol == 0:
                ax.set_ylabel("Unfolded uncertainty\nreduction [%]")
            if i + ncol >= len(obs) and i < len(obs):
                ax.set_xlabel(r"Policy updates [$10^3$]")
                ax.xaxis.set_tick_params(labelbottom=True)
        handles = [Line2D([], [], color="black", ls="--", lw=0.8)] + [
            Line2D([], [], color=color, ls=cfg["linestyles"][a]) for a in arms]
        labels = [METHOD_PRETTY["pretrained"]] + [cfg["arm_labels"][a] for a in arms]
        axes[-1].legend(handles, labels, loc="center", handlelength=2.6, frameon=False)
        written = savefig(fig, out, cfg["stem"], formats)
        plt.close(fig)

    steps = sorted(med.step.unique())
    last = med[med.step == steps[-1]].pivot(index="observable", columns="arm", values="median_reduction_pct")
    gap = med.pivot_table(index="step", columns=["arm", "observable"], values="median_reduction_pct")
    gap = gap["k3"] - gap["k6"]
    lead = [s for s in steps if s > 0 and (gap.loc[s:] > 0).all().all()][0]
    peak = gap.loc[steps[1]:steps[-2]].max().max()
    sec = prov["policy_update_seconds"]
    # paired event-bootstrap intervals for K3 vs K6 at the last step (per-bin 100 [1 - sigma_K3/sigma_K6], median)
    boot = pd.read_csv(repo_path(cfg["data"]) / cfg["bootstrap"]).set_index("observable")
    pb = pd.read_csv(repo_path(cfg["data"]) / "per-bin.csv")
    s_last = pb[pb.step == steps[-1]].pivot_table(index=["observable", "bin"], columns="arm", values="sigma")
    paired = (100 * (1 - s_last.k3 / s_last.k6)).groupby("observable").median()
    np.testing.assert_allclose(paired.loc[boot.index], boot.median_gain_pct, atol=1e-9)
    excl = [o for o in obs if boot.loc[o, "paired_percentile_lo"] > 0]
    within = [o for o in obs if o not in excl]
    late = med[med.step >= lead].sort_values(["arm", "observable", "step"])
    wobble = late.groupby(["arm", "observable"]).median_reduction_pct.diff().abs().dropna()
    name = lambda o: TTBAR_UNFOLD_LABELS[o].replace("Leading", "leading").replace("Subleading", "subleading")
    caption = f"""
**Question.** Does halving the DGPO group size cost unfolded precision?

**Caption.** Halving the group size from K = 6 to K = 3 costs no unfolded precision in this single-run comparison.
The K = 3 median reduction lies above K = 6 on all five observables at every evaluated step from {lead:,} updates on,
by up to {peak:.1f} points; at {steps[-1]:,} updates the gap is {gap.loc[steps[-1]].min():.1f}–{gap.loc[steps[-1]].max():.1f} points
({'; '.join(f"{TTBAR_UNFOLD_LABELS[o]} {last.loc[o, 'k3']:.1f}% vs {last.loc[o, 'k6']:.1f}%" for o in obs)}).
There, a paired event bootstrap (1,000 replicates) excludes zero only for {' and '.join(name(o) for o in excl)}; the
{', '.join(name(o) for o in within)} gaps are within it. From {lead:,} updates on, each curve changes by a median
{wobble.median():.2f} points between neighbouring evaluations (90% below {wobble.quantile(.9):.1f}).
Median over the 16 joint ($m_{{t\\bar t}}$, X) bins of 100 [1 − σ(step)/σ(pretrained)], native nu2flow RooUnfoldSvd
(kreg = 7, Hunfold(2), |Δφ_ℓℓ|/π). Both runs use the DGPO 30/70 hybrid reward, 2,048 events per update, a classifier
refit every 500 updates, the same epoch-115 start and the same pretrained draw (dashed zero line). They differ in
K, i.e. 6,144 vs 12,288 rollout candidates per update, and in an execution-layout detail that gives the same
gradient (six vs three training timesteps per pass). One K = 3 update takes {sec['k3']:.1f} s vs {sec['k6']:.1f} s for K = 6
on one A100 (mean over updates 5,900–5,999, excluding validation and classifier refits). Validation: one candidate
per event (DDIM 20, seed 42), 38,385 selected events, one point every {cfg['step_stride']} updates; the response
matrix is built from the same sample and its MC statistics are not included. No seed repeats.
"""
    write_outputs(out, tables={"source-table.csv": med}, caption=caption,
                  provenance={"inputs": {p.name: sha256(p) for p in sorted(repo_path(cfg["data"]).iterdir())},
                              "steps": [int(s) for s in steps], "svd": prov["svd"]})
    return written
