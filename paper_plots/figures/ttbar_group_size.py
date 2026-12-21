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
    boot = pd.read_csv(repo_path(cfg["data"]) / cfg["bootstrap"]).set_index("observable")
    pb = pd.read_csv(repo_path(cfg["data"]) / "per-bin.csv")
    s_last = pb[pb.step == steps[-1]].pivot_table(index=["observable", "bin"], columns="arm", values="sigma")
    paired = (100 * (1 - s_last.k3 / s_last.k6)).groupby("observable").median()
    np.testing.assert_allclose(paired.loc[boot.index], boot.median_gain_pct, atol=1e-9)
    caption = f"""
**Group size on the 30% selection set.** Matched K = 3 and K = 6 hybrid training runs use the same
epoch-115 starting point and 2,048 events per update. The curves show the median percentage reduction
in unfolded uncertainty over 16 joint bins, relative to their common step-zero prediction.
Each step uses 11,596 events after TT2L cuts, K1/DDIM20, and RooUnfoldSvd with kreg 7 and Hunfold(2).

At the common endpoint of {steps[-1]:,} updates, a paired event bootstrap rebuilds the response
and measured spectrum for each of 1,000 resamples. For K3 versus K6 the direct median gain is
{paired['pt_t1']:.2f}% for leading-top pT, {paired['pt_t2']:.2f}% for subleading-top pT and
{paired['pt_tt']:.2f}% for pair pT. The pointwise 95% intervals exclude zero only for the two
single-top pT observables. The intervals condition on the fitted models and their cached predictions.
"""
    write_outputs(out, tables={"source-table.csv": med,"paired-bootstrap.csv":boot.reset_index()}, caption=caption,
                  provenance={"inputs": {p.name: sha256(p) for p in sorted(repo_path(cfg["data"]).iterdir())},
                              "steps": [int(s) for s in steps], "svd": prov["svd"]})
    return written
