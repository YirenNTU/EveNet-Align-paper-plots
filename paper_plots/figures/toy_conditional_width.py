"""Toy v9: does each preference keep the conditional distribution of the target?

Every generated z is placed relative to the solution it lies nearest to: the offset along the line joining the
event's two solutions, divided by that event's true peak width w(c). Left: the less probable solution (by h(c)),
right: the more probable one. Densities are over all events, so the area of each panel is that solution's share.
Target distribution: exact posterior p(z | c, d) on the same events.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.common import repo_path, savefig, sha256, write_outputs
from styles import result_plot as rp


def load(cfg):
    d = np.load(repo_path(cfg["data"]))
    k = cfg.get("rebin", 1)                                   # merge k adjacent saved bins (exact: counts add)
    edges, n = d["edges"][::k], int(d["n_events"])
    assert (len(d["edges"]) - 1) % k == 0
    rows = []
    for arm in ["target"] + cfg["arms"]:
        more = d[f"{cfg['npz_key'][arm]}_more"].reshape(-1, k).sum(1)
        less = d[f"{cfg['npz_key'][arm]}_less"].reshape(-1, k).sum(1)
        assert more.sum() + less.sum() <= n and more.sum() + less.sum() > 0.97 * n, arm   # within the drawn range
        for side, counts in (("less", less), ("more", more)):
            for i, c in enumerate(counts):
                rows.append((arm, side, edges[i], edges[i + 1], int(c), c / (n * (edges[i + 1] - edges[i]))))
    return pd.DataFrame(rows, columns=["arm", "side", "low", "high", "count", "density"]), edges, n


def make(cfg, style, out_root, formats):
    """Overlaid lines, one panel per solution; colors from the figure's config entry
    (Okabe-Ito, checked for colour-blind contrast), axes as styles/result_plot.py."""
    tab, edges, n = load(cfg)
    out = out_root / cfg["out"]
    color = cfg["colors"]
    lw = {a: cfg["target_lw"] if a == "target" else cfg["line_lw"] for a in color}
    ls = cfg["linestyles"]
    keys = ["target"] + cfg["arms"]
    with rp.context():
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=cfg["fig_in"], gridspec_kw={"wspace": 0.06})
        for ax, side in zip(axes, ("less", "more")):
            for a in cfg["arms"] + ["target"]:          # target drawn last, on top
                t = tab[(tab.arm == a) & (tab.side == side)]
                ax.stairs(t.density.to_numpy(), edges, color=color[a], ls=ls[a], lw=lw[a], baseline=None)
            ax.set_xlim(edges[0], edges[-1])
            ax.set_xticks([-4, -2, 0, 2, 4])
            ax.xaxis.set_major_formatter(rp.minus)
            rp.style_axis(ax)
        axes[1].tick_params(labelleft=False)
        axes[0].xaxis.get_major_ticks()[-1].label1.set_visible(False)   # shared edge labelled once, on the right
        axes[0].set_ylim(0, 1.08 * tab.density.max())
        fig.supxlabel(cfg["xlabel"], y=-0.02, fontsize=plt.rcParams["axes.labelsize"])            # one label for both panels; which side is which: caption
        axes[0].set_ylabel("Density")
        handles = [Line2D([], [], color=color[a], ls=ls[a], lw=lw[a]) for a in keys]
        fig.legend(handles, [cfg["labels"][a] for a in keys], loc="lower center", bbox_to_anchor=(0.5, 0.9),
                   ncol=len(keys), handlelength=1.8, columnspacing=1.2)
        written = savefig(fig, out, cfg["stem"], formats)
        plt.close(fig)

    caption = """
**Question.** Does each preference keep the conditional distribution of the target, or does it change the peak width?

**Caption.** Generated solutions in the synthetic problem around the less probable (left) and the more probable
(right) of each event's two solutions: offset from the nearer solution along the line joining them, in units of
that event's true peak width w(c). Densities are over all events, so each panel's area is that solution's share.
The three DGPO preferences differ in the information they use: distribution-level (classifier term only,
λ_phys = 0), event-level (oracle term only, from matched simulation truth) and combined (λ_phys = 0.3); target
distribution: exact posterior on the same 200,000 events. One training run.
"""
    write_outputs(out, tables={"source-table.csv": tab}, caption=caption,
                  provenance={"inputs": {repo_path(cfg["data"]).name: sha256(repo_path(cfg["data"]))},
                              "n_events": n, "policy_step": 15000})
    return written
