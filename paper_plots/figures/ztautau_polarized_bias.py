"""Z->tautau bias test: shape of the signed cos(theta_k) per tau leg in independently simulated polarized samples
(P = +1, P = -1, 0.5 polarized), divided by the same shape in the nominal (SM) sample, for MC truth, the pretrained
model (epoch 287) and DGPO (combined preference, step 17,000).

Source: "Ztautau polarization over SM bias test run 01/ratios.csv", selection overlap: every curve uses the same events,
those of the preselected prediction inputs that pass the truth selection and the analysis selection of every model
(P = +1 / -1 / 0.5: 160,912 / 196,834 / 177,143 events; nominal denominator 434,824 events, also common). Ten equal bins on [-1, 1]; each sample and its SM
denominator are normalized to unit area per decay group; errors are MC statistical (pointwise one standard error).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.common import repo_path, savefig, sha256, write_outputs
from styles import result_plot as rp


def load(cfg):
    r = pd.read_csv(repo_path(cfg["data"]))
    r = r[(r.selection == cfg["selection"]) & r.curve.isin(cfg["curves"].values())]
    inv = {v: k for k, v in cfg["curves"].items()}
    return r.assign(model=r.curve.map(inv))


def make(cfg, style, out_root, formats):
    """Rows: hadronic / leptonic legs; columns: P = +1, P = -1, 0.5 polarized. Overlaid lines, the paper palette."""
    tab = load(cfg)
    out = out_root / cfg["out"]
    color, ls, keys = cfg["colors"], cfg["linestyles"], list(cfg["curves"])
    lw = {k: cfg["target_lw"] if k == "target" else cfg["line_lw"] for k in keys}
    with rp.context():
        fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=cfg["fig_in"],
                                 gridspec_kw={"wspace": 0.06, "hspace": 0.08})
        for i, grp in enumerate(cfg["groups"]):
            for j, smp in enumerate(cfg["samples"]):
                ax = axes[i, j]
                ax.axhline(1, color="0.35", ls=":", lw=1.2)
                for k in keys[1:] + keys[:1]:                       # MC reference drawn last, on top
                    t = tab[(tab.group == grp) & (tab["sample"] == smp) & (tab.model == k)].sort_values("bin")
                    edges = np.r_[t.low.to_numpy(), t.high.to_numpy()[-1]]
                    ax.stairs(t.ratio.to_numpy(), edges, color=color[k], ls=ls[k], lw=lw[k], baseline=None)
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
        for j in range(2):                                          # shared edges labelled once
            axes[1, j].xaxis.get_major_ticks()[-1].label1.set_visible(False)
        fig.supxlabel(cfg["xlabel"], y=0.025, fontsize=plt.rcParams["axes.labelsize"])
        fig.supylabel(cfg["ylabel"], x=0.04, fontsize=plt.rcParams["axes.labelsize"])
        handles = [Line2D([], [], color=color[k], ls=ls[k], lw=lw[k]) for k in keys]
        fig.legend(handles, [cfg["labels"][k] for k in keys], loc="lower center", bbox_to_anchor=(0.5, 0.93),
                   ncol=len(keys), handlelength=1.8, columnspacing=1.2)
        written = savefig(fig, out, cfg["stem"], formats)
        plt.close(fig)

    caption = """
**Question.** Does the reconstruction reproduce how the tau polarization changes the signed cos(theta_k) shape, and does DGPO add bias?

**Caption.** Shape of the signed cos(theta_k) of each tau leg in independently simulated samples with tau
polarization P = +1 (left), P = -1 (middle) and 0.5 (right), divided by the shape in the nominal sample, for
hadronic (pi, rho; top) and leptonic (e, mu; bottom) legs. Truth: generator taus; models: predicted tau
directions with reconstructed visible particles. All curves use the same events: those passing the truth selection
and the analysis selection of every model. Ten bins; MC statistical uncertainties are below 0.02 and not drawn.
"""
    write_outputs(out, tables={"source-table.csv": tab}, caption=caption,
                  provenance={"inputs": {repo_path(cfg["data"]).name: sha256(repo_path(cfg["data"]))},
                              "selection": cfg["selection"]})
    return written
