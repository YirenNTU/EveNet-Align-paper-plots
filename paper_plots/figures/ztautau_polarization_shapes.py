"""Z->tautau bias test, direct shapes (frozen study 2026-12-08, data/ztautau/polarization-bias/shapes.csv).

Signed cos(theta_k) per tau leg, ten equal bins on [-1, 1], each histogram normalized to 100% per decay group, for the
truth (generator taus), the pretrained model and DGPO, in the nominal sample and the three polarized samples.
Selection from config (shapes.csv holds "overlap", "no-cuts" and "individual-cuts"). The paper figure uses "overlap":
truth and both models on the same events, those passing the truth selection and every model's analysis selection
(nominal / P=+1 / P=-1 / 0.5: 434,824 / 160,912 / 196,834 / 177,143 events). "no-cuts" uses all preselected events
with no selection on any model output (595,012 / 219,006 / 267,709 / 241,392).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.common import repo_path, savefig, sha256, write_outputs
from styles import result_plot as rp


def load(cfg):
    s = pd.read_csv(repo_path(cfg["data"]))
    s = s[(s.selection == cfg["selection"]) & s.curve.isin(cfg["curves"].values())]
    inv = {v: k for k, v in cfg["curves"].items()}
    return s.assign(model=s.curve.map(inv))


def make(cfg, style, out_root, formats):
    tab = load(cfg)
    out = out_root / cfg["out"]
    color, ls, keys = cfg["colors"], cfg["linestyles"], list(cfg["curves"])
    lw = {k: cfg["target_lw"] if k == "target" else cfg["line_lw"] for k in keys}
    with rp.context():
        fig, axes = plt.subplots(2, len(cfg["samples"]), sharex=True, sharey=True, figsize=cfg["fig_in"],
                                 gridspec_kw={"wspace": 0.06, "hspace": 0.08})
        for i, grp in enumerate(cfg["groups"]):
            for j, smp in enumerate(cfg["samples"]):
                ax = axes[i, j]
                for k in keys[1:] + keys[:1]:                       # truth drawn last, on top
                    t = tab[(tab.group == grp) & (tab["sample"] == smp) & (tab.model == k)].sort_values("bin")
                    edges = np.r_[t.low.to_numpy(), t.high.to_numpy()[-1]]
                    ax.stairs(t.percent.to_numpy(), edges, color=color[k], ls=ls[k], lw=lw[k], baseline=None)
                ax.set_xlim(-1, 1)
                ax.set_ylim(*cfg["ylim"])
                ax.set_xticks([-1, -0.5, 0, 0.5, 1])
                ax.xaxis.set_major_formatter(rp.minus)
                rp.style_axis(ax)
                if i == 0:
                    ax.set_title(cfg["sample_titles"][smp], fontsize=plt.rcParams["axes.labelsize"], pad=10)
                if j == len(cfg["samples"]) - 1:
                    ax.annotate(cfg["group_titles"][grp], xy=(1.04, 0.5), xycoords="axes fraction", rotation=270,
                                ha="left", va="center", fontsize=plt.rcParams["axes.labelsize"])
        for j in range(len(cfg["samples"]) - 1):
            axes[1, j].xaxis.get_major_ticks()[-1].label1.set_visible(False)
        fig.supxlabel(cfg["xlabel"], y=0.025, fontsize=plt.rcParams["axes.labelsize"])
        fig.supylabel(cfg["ylabel"], x=0.05, fontsize=plt.rcParams["axes.labelsize"])
        handles = [Line2D([], [], color=color[k], ls=ls[k], lw=lw[k]) for k in keys]
        fig.legend(handles, [cfg["labels"][k] for k in keys], loc="lower center", bbox_to_anchor=(0.5, 0.93),
                   ncol=len(keys), handlelength=1.8, columnspacing=1.2)
        written = savefig(fig, out, cfg["stem"], formats)
        plt.close(fig)
    caption = """
**Caption.** Signed cos(theta_k) of each tau leg in the nominal sample and in independently simulated samples with
polarization P = +1, P = -1 and 0.5, for hadronic (pi, rho) and leptonic (e, mu) decays, normalized per panel.
Truth: generator taus; models: predicted tau directions with reconstructed visible particles. All curves use the same
events. MC statistical uncertainties are below 0.1 percentage points and not shown.
"""
    write_outputs(out, tables={"source-table.csv": tab}, caption=caption,
                  provenance={"inputs": {repo_path(cfg["data"]).name: sha256(repo_path(cfg["data"]))},
                              "selection": cfg["selection"], "study": "data/ztautau/polarization-bias (frozen 2026-12-08)"})
    return written
