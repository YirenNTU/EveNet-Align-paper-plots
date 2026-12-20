"""ttbar: how do the three DGPO preferences evolve during training?

Top row: median over the 16 joint (m_tt, X) bins of 100 [1 - sigma(step)/sigma(pretrained)] (unfolded uncertainty).
Bottom row: 100 [1 - W1(step)/W1(pretrained)] of the neutrino / top-mass marginals (unbinned Wasserstein-1 to MC).
All three arms start from the same pretrained draw; each curve uses the full available selection grid.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.common import clean_ticks, figsize, padded_limits, repo_path, savefig, sha256, write_outputs, zero_line
from styles.style import METHOD_COLORS, METHOD_PRETTY, TTBAR_DIST_SHORT, TTBAR_UNFOLD_LABELS

ARM_METHOD = {"nominal": "dgpo_hybrid", "truth": "dgpo_truth", "classifier": "dgpo_classifier"}


def load(cfg):
    root = repo_path(cfg["data"])
    bins = pd.read_csv(root / "per-bin.csv")
    w1 = pd.read_csv(root / "distributions-w1.csv")
    prov = json.loads((root / "provenance.json").read_text())
    assert prov["subset"]=="selection" and prov["selected_events"]==11596
    assert len({prov["inputs"][f"{a}0"]["candidates_sha256"] for a in cfg["arms"]})==1
    keys = ["arm","observable","step"]
    assert not bins.duplicated(keys+["bin"]).any() and (bins.groupby(keys).size()==16).all()
    red = 100*(1-bins.sigma/bins.baseline_sigma)
    np.testing.assert_allclose(red,bins.reduction_pct,atol=1e-9)
    unc = bins.groupby(keys).agg(median=("reduction_pct","median"),
                                 improved=("reduction_pct",lambda x:int((x>0).sum()))).reset_index()
    np.testing.assert_allclose(100*(1-w1.model_w1/w1.pretrain_w1),w1.improvement_pct,atol=1e-9)
    for arm in cfg["arms"]:
        assert set(unc[unc.arm==arm].step)==set(w1[w1.arm==arm].step)
    return unc,w1.sort_values(keys),prov


def make(cfg, style, out_root, formats):
    unc, w1, prov = load(cfg)
    out = out_root / cfg["out"]
    uobs, dobs = cfg["unfold_observables"], cfg["dist_observables"]
    ls = cfg["linestyles"]
    with style.context():
        fig, axes = plt.subplots(2, len(uobs), sharex=True, layout="constrained",
                                 figsize=figsize(cfg["width_mm"], cfg["height_mm"]))
        ulim = padded_limits(unc["median"])
        dlim = padded_limits(w1["improvement_pct"])
        for j, o in enumerate(uobs):
            ax = axes[0, j]
            zero_line(ax)
            for a in cfg["arms"]:
                t = unc[(unc.arm == a) & (unc.observable == o)]
                ax.plot(t.step / 1000, t["median"], color=METHOD_COLORS[ARM_METHOD[a]], ls=ls[a])
            ax.set_ylim(*ulim)
            ax.set_title(TTBAR_UNFOLD_LABELS[o])
            if j:
                ax.tick_params(labelleft=False)
            clean_ticks(ax)
        axes[0, 0].set_ylabel("Unfolded uncertainty\nreduction [%]")
        for j in range(len(uobs)):
            ax = axes[1, j]
            if j >= len(dobs):
                ax.axis("off")
                continue
            o = dobs[j]
            zero_line(ax)
            for a in cfg["arms"]:
                t = w1[(w1.arm == a) & (w1.observable == o)]
                ax.plot(t.step / 1000, t.improvement_pct, color=METHOD_COLORS[ARM_METHOD[a]], ls=ls[a])
            ax.set_ylim(*dlim)
            ax.set_title(cfg["dist_titles"][o])
            if j:
                ax.tick_params(labelleft=False)
            ax.set_xlabel(r"Policy updates [$10^3$]")
            clean_ticks(ax)
        axes[1, 0].set_ylabel("Distribution W1\nimprovement [%]")
        axes[0, -1].set_xlabel(r"Policy updates [$10^3$]")
        axes[0, -1].xaxis.set_tick_params(labelbottom=True)
        axes[1, 0].set_xlim(0, unc.step.max() / 1000)
        handles = [Line2D([], [], color="black", ls="--", lw=0.8)] + [
            Line2D([], [], color=METHOD_COLORS[ARM_METHOD[a]], ls=ls[a]) for a in cfg["arms"]]
        labels = [METHOD_PRETTY["pretrained"]] + [cfg["arm_labels"][a] for a in cfg["arms"]]
        axes[1, -1].legend(handles, labels, loc="center", handlelength=2.6, frameon=False)
        written = savefig(fig, out, cfg["stem"], formats)
        plt.close(fig)

    steps = sorted(unc.step.unique())
    caption = f"""
**DGPO reward histories on the 30% selection set.** Each curve follows the available checkpoints
every {prov['stride']} updates, ending at {unc.loc[unc.arm=='nominal','step'].max():,} for hybrid,
{unc.loc[unc.arm=='truth','step'].max():,} for oracle only and {unc.loc[unc.arm=='classifier','step'].max():,} for classifier only.
The upper row shows median uncertainty reduction over 16 joint bins. The lower row shows
unbinned W₁ reduction, pooling both legs and using circular distance for φ. Top mass uses
reconstructed visible particles and MC neutrinos as the reference. Each curve uses its matched
epoch-115 draw, K1/DDIM20 and 11,596 events after cuts. The response and measured histogram
share events. Error propagation excludes response MC statistics.
"""
    inputs = {p.name: sha256(p) for p in sorted(repo_path(cfg["data"]).iterdir())}
    write_outputs(out, tables={"source-table-unfolding.csv": unc, "source-table-w1.csv": w1}, caption=caption,
                  provenance={"inputs": inputs, "steps": [int(s) for s in steps], "svd": prov["svd"], "w1": prov["w1"]})
    return written
