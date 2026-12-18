"""ttbar: how does the FPD of the three DGPO preferences evolve during post-training?

FPD relative to the shared pretrained draw, FPD(step) / FPD(step 0), on a log axis, every 500 policy updates, for the
30/70 hybrid, classifier-only and truth-only runs; each run's reported checkpoint is marked with a star. FPD
definition as in the paper table (prepare/compute_fpd.py::fpd; full sample, 6 Cartesian neutrino components, no
extrapolation). No intervals, like the paper's other training curves.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from figures.common import repo_path, savefig, sha256, write_outputs
from styles import result_plot as rp
from styles.style import METHOD_COLORS, METHOD_PRETTY


def load(cfg):
    root = repo_path(cfg["data"])
    tab = pd.read_csv(root / "fpd-every500.csv")
    prov = json.loads((root / "provenance.json").read_text())
    base = tab.loc[tab.policy_step == 0, "fpd"]
    assert (base == base.iloc[0]).all(), "runs do not share the step-0 draw"
    np.testing.assert_allclose(tab.fpd_ratio, tab.fpd / base.iloc[0], rtol=1e-12)
    np.testing.assert_allclose(tab.reduction_pct, 100 * (1 - tab.fpd_ratio), atol=1e-9)
    for arm in cfg["arms"]:
        rep = tab[(tab.arm == arm) & tab.reported_checkpoint]
        assert len(rep) == 1 and abs(rep.reduction_pct.item() - prov["runs"][arm]["paper_reduction_pct"]) < 0.05
    return tab, prov


def make(cfg, style, out_root, formats):
    tab, prov = load(cfg)
    out = out_root / cfg["out"]
    with rp.context():
        fig, ax = plt.subplots(figsize=cfg["fig_in"])
        ax.axhline(1.0, color=METHOD_COLORS["pretrained"], ls="--", lw=rp.REF_LINE_WIDTH, zorder=1)
        handles, labels = [], []
        for arm in cfg["arms"]:
            color = METHOD_COLORS[cfg["method_key"][arm]]
            t = tab[tab.arm == arm]
            c = t[t.every_stride].sort_values("policy_step")
            r = t[t.reported_checkpoint].iloc[0]
            ax.plot(c.policy_step / 1000, c.fpd_ratio, "o-", color=color, lw=rp.LINE_WIDTH, ms=6, zorder=3)
            ax.plot(r.policy_step / 1000, r.fpd_ratio, "*", color=color, mec="black", mew=1.0, ms=17, zorder=4)
            handles.append(Line2D([], [], color=color, marker="o", lw=rp.LINE_WIDTH, ms=6))
            labels.append(METHOD_PRETTY[cfg["method_key"][arm]])
        handles += [Line2D([], [], color="white", marker="*", mec="black", mew=1.0, ls="", ms=15),
                    Line2D([], [], color=METHOD_COLORS["pretrained"], ls="--", lw=rp.REF_LINE_WIDTH)]
        labels += ["Reported checkpoint", METHOD_PRETTY["pretrained"]]
        ax.set_yscale("log")
        ax.set_ylim(*cfg["ylim"])
        ax.set_xlim(-0.2, tab.policy_step.max() / 1000 + 0.2)
        ax.set_xlabel(r"Policy updates [$10^3$]")
        ax.set_ylabel("FPD / FPD(pretrained)")
        rp.style_axis(ax)
        ax.yaxis.set_major_locator(FixedLocator(cfg["yticks"]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(rp.minus)
        ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.8)
        written = savefig(fig, out, cfg["stem"], formats)
        plt.close(fig)

    rep = tab[tab.reported_checkpoint].set_index("arm")
    hyb = tab[(tab.arm == "hybrid") & tab.every_stride & (tab.policy_step >= cfg["late_from"])]
    cls = tab[(tab.arm == "classifier") & tab.every_stride & (tab.policy_step >= 1000)]
    tru = tab[(tab.arm == "truth") & tab.every_stride].sort_values("policy_step")
    assert (np.diff(tru.fpd) > 0).all()
    floor = prov["mc_half_split_floor"]
    caption = f"""
**Question.** How does the FPD of each DGPO preference evolve during post-training, and are the reported checkpoints
typical of their runs?

**Caption.** The classifier-only preference reaches most of its FPD gain within the first 500 updates, the hybrid
improves slowly and unevenly, and the truth-only preference moves steadily away from the MC. FPD between the
reconstructed and MC neutrino momenta, relative to the pretrained model (dashed line), every {cfg['stride']} policy
updates; stars mark the checkpoints reported in the paper table (reductions {rep.loc['classifier', 'reduction_pct']:.1f}%,
{rep.loc['hybrid', 'reduction_pct']:.1f}% and {rep.loc['truth', 'reduction_pct']:.1f}%). From 1,000 updates on, the
classifier-only reduction stays between {cls.reduction_pct.min():.0f}% and {cls.reduction_pct.max():.0f}%; from
{cfg['late_from']:,} updates on, the hybrid reduction lies between {hyb.reduction_pct.min():.0f}% and
{hyb.reduction_pct.max():.0f}%; the truth-only FPD grows at every evaluated step, to {tru.fpd_ratio.iloc[-1]:.1f} times the
pretrained value at {int(tru.policy_step.iloc[-1]):,} updates. FPD: squared Gaussian Fréchet distance of the six
Cartesian neutrino momentum components, standardized with the MC mean and standard deviation, on all
{int(tab.events.iloc[0]):,} validation events paired event by event, without extrapolation to infinite sample size. All
runs start from the same pretrained draw. For scale, two disjoint halves of the MC sample differ by
{floor['mean'] / prov['pretrained_fpd']:.2f} times the pretrained FPD. One training run per preference; no intervals.
"""
    write_outputs(out, tables={"source-table.csv": tab.drop(columns="candidates_sha256")}, caption=caption,
                  provenance={"inputs": {p.name: sha256(p) for p in sorted(repo_path(cfg["data"]).iterdir())},
                              "runs": prov["runs"], "definition": prov["definition"]})
    return written
