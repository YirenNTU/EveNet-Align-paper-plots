"""ttbar: how do the three DGPO preferences evolve during training?

Top row: median over the 16 joint (m_tt, X) bins of 100 [1 - sigma(step)/sigma(pretrained)] (unfolded uncertainty).
Bottom row: 100 [1 - W1(step)/W1(pretrained)] of the neutrino / top-mass marginals (unbinned Wasserstein-1 to MC).
All three arms start from the same pretrained draw; only steps evaluated for every arm are drawn.
"""
from __future__ import annotations

import json
import statistics

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.common import clean_ticks, figsize, padded_limits, repo_path, savefig, sha256, write_outputs, zero_line
from styles.style import METHOD_COLORS, METHOD_PRETTY, TTBAR_DIST_SHORT, TTBAR_UNFOLD_LABELS

ARM_METHOD = {"nominal": "dgpo_hybrid", "truth": "dgpo_truth", "classifier": "dgpo_classifier"}


def load(cfg):
    root = repo_path(cfg["data"])
    unc = pd.read_csv(root / "uncertainty.csv")
    w1 = pd.read_csv(root / "distributions-w1.csv")
    prov = json.loads((root / "provenance.json").read_text())
    arms = cfg["arms"]
    # every arm must share the exact pretrained draw
    assert len({prov["inputs"][f"{a}0"]["candidates_sha256"] for a in arms}) == 1, "arms do not share the pretrained draw"
    unc, w1 = unc[unc.arm.isin(arms)], w1[w1.arm.isin(arms)]
    steps = sorted(set.intersection(*[set(unc[unc.arm == a].step) for a in arms]))
    # recompute every median from the saved per-bin unfolded errors
    for r in unc.itertuples():
        b = pd.read_csv(root / f"{r.arm}-0-unfolding.csv")
        m = pd.read_csv(root / f"{r.arm}-{r.step}-unfolding.csv")
        col = f"{r.observable}_prednu_unfold_error"
        red = 100 * (1 - m[col].to_numpy() / b[col].to_numpy())
        assert len(red) == 16 and abs(statistics.median(red) - r.median) < 1e-9, (r.arm, r.step, r.observable)
    np.testing.assert_allclose(100 * (1 - w1.model_w1 / w1.pretrain_w1), w1.improvement_pct, atol=1e-9)
    zero_u = pd.DataFrame([(a, 0, o, 0.0) for a in arms for o in cfg["unfold_observables"]],
                          columns=["arm", "step", "observable", "median"])
    zero_d = pd.DataFrame([(a, 0, o, 0.0) for a in arms for o in cfg["dist_observables"]],
                          columns=["arm", "step", "observable", "improvement_pct"])
    unc = pd.concat([zero_u, unc[unc.step.isin(steps)][["arm", "step", "observable", "median", "improved"]]])
    w1 = pd.concat([zero_d, w1[w1.step.isin(steps)][["arm", "step", "observable", "unit", "pretrain_w1", "model_w1",
                                                       "improvement_pct"]]])
    return unc.sort_values(["arm", "observable", "step"]), w1.sort_values(["arm", "observable", "step"]), prov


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
**Question.** Does the ordering of the three DGPO preferences hold during training, and has each arm stopped changing?

**Caption.** Top: median over the 16 joint ($m_{{t\\bar t}}$, X) bins of 100 [1 − σ(step)/σ(pretrained)], native
nu2flow RooUnfoldSvd (kreg = 7, Hunfold(2), |Δφ_ℓℓ|/π absolute wrapped). Bottom: 100 [1 − W1(step)/W1(pretrained)]
for the unbinned Wasserstein-1 distance to the MC reference (φ on the circle; neutrino legs pooled; top mass: the same reconstructed b jet and lepton with the MC neutrino). Hybrid = 0.7 classifier + 0.3 p4 winner; classifier only;
truth only = uniform + 0.3 p4 winner (MC-supervised, no classifier). All arms K = 6, batch 2,048, same epoch-115
pretrained draw (dashed zero line), raw K = 1 / DDIM 20 (seed 42), 56,343 input / 38,385 selected events. Steps drawn: {steps}
(every step evaluated for all three arms). Same-sample response, response-MC statistics excluded, no intervals.
"""
    inputs = {p.name: sha256(p) for p in sorted(repo_path(cfg["data"]).iterdir())}
    write_outputs(out, tables={"source-table-unfolding.csv": unc, "source-table-w1.csv": w1}, caption=caption,
                  provenance={"inputs": inputs, "steps": [int(s) for s in steps], "svd": prov["svd"], "w1": prov["w1"]})
    return written
