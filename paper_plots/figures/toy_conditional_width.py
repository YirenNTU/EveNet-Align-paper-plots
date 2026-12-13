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


def edges_of(cfg):
    lo, hi = cfg["range"]
    nb = round((hi - lo) / cfg["bin_width"])
    assert abs(nb * cfg["bin_width"] - (hi - lo)) < 1e-9, "range must be a whole number of bins"
    return np.linspace(lo, hi, nb + 1)


def counts_from_events(cfg):
    """Histogram the per-event offsets (data/toy/v9/conditional-events.npz) with any range and bin width."""
    d = np.load(repo_path(cfg["events"]))
    edges, n = edges_of(cfg), int(d["n_events"])
    out = {}
    for arm in ["target"] + cfg["arms"]:
        key = cfg["npz_key"][arm]
        r, side = d[f"{key}_offset"], d[f"{key}_side"]
        out[arm] = {"more": np.histogram(r[side > 0], edges)[0], "less": np.histogram(r[side < 0], edges)[0]}
    return out, edges, n


def counts_from_histograms(cfg):
    """Fallback: the frozen 80-bin histograms (conditional-width.npz); only merges of k adjacent bins are possible."""
    d = np.load(repo_path(cfg["data"]))
    k = cfg.get("rebin", 1)
    assert (len(d["edges"]) - 1) % k == 0
    out = {arm: {s: d[f"{cfg['npz_key'][arm]}_{s}"].reshape(-1, k).sum(1) for s in ("more", "less")}
           for arm in ["target"] + cfg["arms"]}
    return out, d["edges"][::k], int(d["n_events"])


def load(cfg):
    counts, edges, n = counts_from_events(cfg) if cfg.get("events") else counts_from_histograms(cfg)
    rows = []
    for arm, c in counts.items():
        inside = c["more"].sum() + c["less"].sum()
        assert 0 < inside <= n, arm
        if cfg.get("events") is None or tuple(cfg["range"]) == (-4.0, 4.0):
            assert inside > 0.97 * n, arm                       # nearly every sample lies within +-4 w
        for side in ("less", "more"):
            for i, v in enumerate(c[side]):
                rows.append((arm, side, edges[i], edges[i + 1], int(v), v / (n * (edges[i + 1] - edges[i]))))
    return pd.DataFrame(rows, columns=["arm", "side", "low", "high", "count", "density"]), edges, n


def source(cfg):
    p = repo_path(cfg["events"] if cfg.get("events") else cfg["data"])
    return {p.name: sha256(p)}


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
            ax.set_xticks([v for v in (-4, -2, 0, 2, 4) if edges[0] <= v <= edges[-1]])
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
                  provenance={"inputs": source(cfg), "n_events": n, "policy_step": 15000,
                              "bins": [float(edges[0]), float(edges[-1]), len(edges) - 1]})
    return written
