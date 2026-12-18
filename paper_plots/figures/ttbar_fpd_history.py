"""ttbar: how does the FPD of the DGPO 30/70 hybrid evolve during post-training?

FPD reduction relative to the pretrained draw, 100 [1 - FPD(step) / FPD(step 0)], every 500 policy updates, with
paired event-bootstrap 95% intervals; the reported checkpoint (7,300 updates) is marked. FPD definition as in the
paper table (prepare/compute_fpd.py::fpd; full sample, 6 Cartesian neutrino components, no extrapolation).
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figures.common import repo_path, savefig, sha256, write_outputs
from styles import result_plot as rp
from styles.style import METHOD_COLORS


def load(cfg):
    root = repo_path(cfg["data"])
    tab = pd.read_csv(root / "fpd-every500.csv")
    prov = json.loads((root / "provenance.json").read_text())
    base = tab.loc[tab.policy_step == 0, "fpd"].item()
    np.testing.assert_allclose(tab.reduction_pct, 100 * (1 - tab.fpd / base), atol=1e-9)
    rep = tab[tab.reported_checkpoint]
    assert len(rep) == 1 and abs(rep.reduction_pct.item() - cfg["paper_reduction_pct"]) < 0.05, rep
    return tab, prov


def make(cfg, style, out_root, formats):
    tab, prov = load(cfg)
    out = out_root / cfg["out"]
    color = METHOD_COLORS["dgpo_hybrid"]
    curve = tab[tab.every_stride].sort_values("policy_step")
    rep = tab[tab.reported_checkpoint].iloc[0]
    x = curve.policy_step / 1000
    with rp.context():
        fig, ax = plt.subplots(figsize=cfg["fig_in"])
        ax.axhline(0.0, color=METHOD_COLORS["pretrained"], ls="--", lw=rp.REF_LINE_WIDTH, zorder=1)
        ax.fill_between(x, curve.reduction_ci_low, curve.reduction_ci_high, color=color, alpha=0.2, lw=0, zorder=2)
        ax.plot(x, curve.reduction_pct, "o-", color=color, lw=rp.LINE_WIDTH, ms=7, zorder=3)
        ax.errorbar(rep.policy_step / 1000, rep.reduction_pct,
                    yerr=[[rep.reduction_pct - rep.reduction_ci_low], [rep.reduction_ci_high - rep.reduction_pct]],
                    fmt="*", color="black", ms=17, elinewidth=2.0, capsize=4, capthick=2.0, zorder=4)
        ax.set_xlim(-0.2, curve.policy_step.max() / 1000 + 0.2)
        ax.set_xlabel(r"Policy updates [$10^3$]")
        ax.set_ylabel("FPD reduction [%]")
        rp.style_axis(ax)
        ax.xaxis.set_major_formatter(rp.minus)
        ax.yaxis.set_major_formatter(rp.minus)
        handles = [Line2D([], [], color=color, marker="o", lw=rp.LINE_WIDTH, ms=7), Patch(color=color, alpha=0.2),
                   Line2D([], [], color="black", marker="*", ls="", ms=15),
                   Line2D([], [], color=METHOD_COLORS["pretrained"], ls="--", lw=rp.REF_LINE_WIDTH)]
        labels = ["DGPO", "95% interval", "Reported checkpoint", "Pretrained model"]
        ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.8)
        written = savefig(fig, out, cfg["stem"], formats)
        plt.close(fig)

    late = curve[curve.policy_step >= cfg["late_from"]]
    floor = prov["mc_half_split_floor"]
    caption = f"""
**Question.** Does the FPD improvement of the combined DGPO preference build up during training, and is the
reported checkpoint typical of the late phase?

**Caption.** FPD between the reconstructed and MC neutrino momenta, as a reduction relative to the pretrained model,
100 [1 − FPD/FPD_pretrained], every {cfg['stride']} policy updates of the combined-preference (30/70 hybrid) DGPO run
in $t\\bar t$; star: the reported checkpoint at {int(rep.policy_step):,} updates ({rep.reduction_pct:.1f}%). From
{cfg['late_from']:,} updates on the reduction lies between {late.reduction_pct.min():.0f}% and {late.reduction_pct.max():.0f}%.
FPD: squared Gaussian Fréchet distance of the six Cartesian neutrino momentum components, standardized with the MC
mean and standard deviation, on all {int(rep.events):,} validation events paired event by event, without
extrapolation to infinite sample size. Band and error bar: paired event-bootstrap 95% intervals
({prov['bootstrap']['replicates']:,} replicates), covering event sampling only (one generated sample per event). For
scale, two disjoint halves of the MC sample differ by FPD = {1e3 * floor['mean']:.1f} × 10⁻³ against
{1e3 * curve.fpd.iloc[0]:.1f} × 10⁻³ for the pretrained model. One training run.
"""
    write_outputs(out, tables={"source-table.csv": tab.drop(columns="candidates_sha256")}, caption=caption,
                  provenance={"inputs": {p.name: sha256(p) for p in sorted(repo_path(cfg["data"]).iterdir())},
                              "run": prov["run"], "definition": prov["definition"]})
    return written
