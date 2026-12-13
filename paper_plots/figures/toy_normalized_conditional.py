"""Toy v9: the normalized conditional distribution, all events stacked on one axis.

Same histograms as toy_conditional_width (per-event offsets, data/toy/v9/conditional-events.npz): each generated z is projected on the
line joining its event's two solutions, oriented so the solution favoured by h(c) is on the right, and its offset
from the nearer solution is divided by that event's true peak width w(c). Here the two solutions are drawn on one
axis, the less probable at -4 and the more probable at +4 (in units of w), as in mirror_v5_normalized_conditional.py.
With range (-4, 4) and gap 4 the two halves join exactly at 0.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MultipleLocator

from figures.common import repo_path, savefig, sha256, write_outputs
from figures.toy_conditional_width import load, source
from styles import result_plot as rp


def make(cfg, style, out_root, formats):
    """One panel, overlaid lines; colors from the figure's config entry, axes as styles/result_plot.py."""
    tab, edges, n = load(cfg)
    gap = cfg["gap"]
    assert edges[0] >= -gap and edges[-1] <= gap, "range must fit inside +-gap so the two halves do not overlap"
    out = out_root / cfg["out"]
    color, ls = cfg["colors"], cfg["linestyles"]
    lw = {a: cfg["target_lw"] if a == "target" else cfg["line_lw"] for a in color}
    keys = ["target"] + cfg["arms"]
    joined = np.concatenate([edges - gap, edges[1:] + gap])        # less half on [-2 gap, 0], more half on [0, 2 gap]
    tab = tab.assign(position_low=np.where(tab.side == "less", tab.low - gap, tab.low + gap),
                     position_high=np.where(tab.side == "less", tab.high - gap, tab.high + gap))
    with rp.context():
        fig, ax = plt.subplots(figsize=cfg["fig_in"])
        for a in cfg["arms"] + ["target"]:                          # target drawn last, on top
            dens = np.concatenate([tab[(tab.arm == a) & (tab.side == s)].density.to_numpy() for s in ("less", "more")])
            ax.stairs(dens, joined, color=color[a], ls=ls[a], lw=lw[a], baseline=None)
        ax.axvline(0, color="0.35", ls="--", lw=1.2)
        ax.set_xlim(joined[0], joined[-1])
        major = [-gap - 2, -gap, -gap + 2, gap - 2, gap, gap + 2]
        ax.xaxis.set_major_locator(FixedLocator(major))
        ax.set_xticklabels([rp.minus(v, None) for v in (-2, 0, 2, -2, 0, 2)])   # offset from each solution
        ax.xaxis.set_minor_locator(MultipleLocator(0.5))
        rp.style_axis(ax)
        ax.set_ylim(0, 1.08 * tab.density.max())
        ax.set_xlabel(cfg["xlabel"])
        ax.set_ylabel("Density")
        handles = [Line2D([], [], color=color[a], ls=ls[a], lw=lw[a]) for a in keys]
        fig.legend(handles, [cfg["labels"][a] for a in keys], loc="lower center", bbox_to_anchor=(0.5, 0.9),
                   ncol=len(keys), handlelength=1.8, columnspacing=1.2)
        written = savefig(fig, out, cfg["stem"], formats)
        plt.close(fig)

    caption = """
**Question.** Over all events together, does each preference reproduce the target's two-peak conditional distribution?

**Caption.** Normalized conditional distribution of the generated solutions in the synthetic problem, all events
stacked. Each sample is placed by its offset from the nearer of its event's two solutions, along the line joining
them and in units of that event's true peak width w; the less probable solution (by h) is drawn on the left, the
more probable on the right, separated by the dashed line. The three DGPO preferences differ in the information
they use: distribution-level (classifier term only, λ_phys = 0), event-level (oracle term only, from matched
simulation truth) and combined (λ_phys = 0.3); target distribution: exact posterior on the same 200,000 events.
One training run.
"""
    write_outputs(out, tables={"source-table.csv": tab}, caption=caption,
                  provenance={"inputs": source(cfg),
                              "n_events": n, "policy_step": 15000, "gap_in_w": gap})
    return written
