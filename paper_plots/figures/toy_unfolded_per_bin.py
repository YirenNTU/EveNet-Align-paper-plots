"""Toy v9: how much does each preference reduce the unfolded uncertainty of the POI, bin by bin?

Top: relative unfolded uncertainty per cos(omega) bin (omega: the angle the manuscript calls omega; alpha is taken by the POI and the noise schedule) (Asimov, 50,000 events, mean of 5 replicas).
Bottom: 100 [1 - sigma_bin(model) / sigma_bin(pretrained)]. Target distribution: exact posterior.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


from figures.common import repo_path, savefig, sha256, write_outputs
from styles import result_plot as rp


def load(cfg):
    summ = json.loads(repo_path(cfg["data"]).read_text())["models"]
    rows = []
    for a, key in cfg["summary_key"].items():
        m = summ[key]
        rel = np.asarray(m["rel_bin_unc"], float)
        assert rel.shape == (4,) and (rel > 0).all(), a
        e = cfg["edges"]
        for i, r in enumerate(rel):
            rows.append((a, i, f"[{e[i]:g}, {e[i + 1]:g}]", 100 * r, m["sigma_asimov"]))
    tab = pd.DataFrame(rows, columns=["arm", "bin", "cos_omega_bin", "rel_unc_pct", "sigma_xi_asimov"])
    base = tab[tab.arm == "pretrained"].set_index("bin").rel_unc_pct
    tab["reduction_vs_pretrained_pct"] = 100 * (1 - tab.rel_unc_pct / tab.bin.map(base))
    return tab


def make(cfg, style, out_root, formats):
    """Overlaid lines with an attached reduction panel; colors from the figure's
    config entry (Okabe-Ito, checked for colour-blind contrast), axes as styles/result_plot.py."""
    tab = load(cfg)
    out = out_root / cfg["out"]
    color = cfg["colors"]
    lw = {a: cfg["target_lw"] if a == "target" else cfg["line_lw"] for a in color}
    ls = cfg["linestyles"]
    x = np.asarray(cfg["edges"], float)
    with rp.context():
        fig, (top, bot) = plt.subplots(2, 1, sharex=True, figsize=cfg["fig_in"],
                                       gridspec_kw={"height_ratios": [2, 1], "hspace": 0.0})
        bot.axhline(0.0, color=color["pretrained"], lw=lw["pretrained"], zorder=1)
        for a in ["pretrained"] + cfg["arms"] + ["target"]:
            t = tab[tab.arm == a].sort_values("bin")
            top.stairs(t.rel_unc_pct.to_numpy(), x, color=color[a], ls=ls[a], lw=lw[a], baseline=None)
            if a != "pretrained":
                bot.stairs(t.reduction_vs_pretrained_pct.to_numpy(), x, color=color[a], ls=ls[a], lw=lw[a],
                           baseline=None)
        top.set_ylim(0, 1.12 * tab.rel_unc_pct.max())
        lo, hi = tab.reduction_vs_pretrained_pct.min(), tab.reduction_vs_pretrained_pct.max()
        bot.set_ylim(lo - 0.25 * (hi - lo), hi + 0.25 * (hi - lo))
        bot.set_yticks([0, 20, 40])
        top.set_ylabel("Relative unfolded\nuncertainty [%]")
        bot.set_ylabel("Reduction [%]")
        bot.set_xlim(x[0], x[-1])
        bot.set_xticks(x)
        bot.set_xlabel(r"$\cos\omega$")
        for ax in (top, bot):
            rp.style_axis(ax)
            ax.xaxis.set_major_formatter(rp.minus)
            ax.yaxis.set_major_formatter(rp.minus)
        top.yaxis.get_major_ticks()[0].label1.set_visible(False)   # no 0 label touching the lower panel
        keys = ["target", "pretrained"] + cfg["arms"]
        handles = [Line2D([], [], color=color[a], ls=ls[a], lw=lw[a]) for a in keys]
        fig.legend(handles, [cfg["labels"][a] for a in keys], loc="lower center", bbox_to_anchor=(0.5, 0.885),
                   ncol=2, handlelength=1.8)
        written = savefig(fig, out, cfg["stem"], formats)
        plt.close(fig)

    caption = """
**Question.** Which preference lowers the unfolded uncertainty of the parameter of interest, and in which bins?

**Caption.** Relative unfolded uncertainty in each cos ω bin (top) and its reduction relative to the pretrained
model, 100 [1 − σ/σ_pretrained] (bottom), in the synthetic problem. Response-matrix inversion, expected (Asimov) uncertainty for 50,000
events, mean of five independent response panels. The three DGPO preferences differ in the
information they use: distribution-level (classifier term only, λ_phys = 0), event-level (oracle term only, from
matched simulation truth) and combined (λ_phys = 0.3); target distribution: exact posterior. One training run.
"""
    write_outputs(out, tables={"source-table.csv": tab}, caption=caption,
                  provenance={"inputs": {repo_path(cfg["data"]).name: sha256(repo_path(cfg["data"]))},
                              "policy_step": 15000})
    return written
