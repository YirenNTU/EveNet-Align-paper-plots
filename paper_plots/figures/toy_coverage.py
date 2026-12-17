"""Toy v9: do the unfolded 68% intervals of each model contain the true POI at the nominal rate?

For every model and true xi (0.3, 0.5, 0.7): 500 fresh 50,000-event pseudo-experiments, each unfolded by
response-matrix inversion; the interval is xi_hat +- sqrt(sigma_stat^2 + sigma_resp^2) (Poisson plus
response-panel statistics). Coverage = fraction of intervals containing the true xi; error bar = binomial
sqrt(c(1-c)/n); grey band = predeclared acceptance 0.6827 +- 2 sqrt(0.6827 * 0.3173 / n).
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.common import repo_path, savefig, sha256, write_outputs
from styles import result_plot as rp

NOMINAL = 0.6827


def load(cfg):
    rows = []
    for arm, key in cfg["coverage_key"].items():
        path = repo_path(cfg["data_dir"]) / f"fresh-coverage-step15000-{key}.json"
        d = json.loads(path.read_text())["models"][key]
        hits_all, widths_all = [], []
        for xi in cfg["xis"]:
            r = d[str(xi)]
            xh, s = np.asarray(r["xi_hat"]), np.hypot(r["sigma_stat"], r["sigma_resp"])
            hit, w = np.abs(xh - xi) <= s, 2 * s
            hits_all.append(hit)
            widths_all.append(w)
            assert abs(hit.mean() - r["cov_tot_true"]) < 1e-12, (arm, xi)
            rows.append((arm, str(xi), len(hit), hit.mean(), w.mean()))
        hit, w = np.concatenate(hits_all), np.concatenate(widths_all)
        assert abs(hit.mean() - d["all"]["coverage_tot_true"]) < 1e-12 and abs(w.mean() - d["all"]["width"]) < 1e-12
        rows.append((arm, "all", len(hit), hit.mean(), w.mean()))
    tab = pd.DataFrame(rows, columns=["arm", "xi_true", "n_pseudo_experiments", "coverage", "mean_width_2sigma"])
    tab["coverage_binomial_err"] = np.sqrt(tab.coverage * (1 - tab.coverage) / tab.n_pseudo_experiments)
    tab["accepted_band_halfwidth"] = 2 * np.sqrt(NOMINAL * (1 - NOMINAL) / tab.n_pseudo_experiments)
    tab["inside_band"] = (tab.coverage - NOMINAL).abs() <= tab.accepted_band_halfwidth
    return tab


def make(cfg, style, out_root, formats):
    """One row per model, one marker per true xi; colors and names from the toy palette in config.py."""
    tab = load(cfg)
    out = out_root / cfg["out"]
    color, labels, marker = cfg["colors"], cfg["labels"], cfg["markers"]
    order = cfg["rows"]
    off = dict(zip(cfg["xis"], (-0.22, 0.0, 0.22)))
    n = int(tab[tab.xi_true != "all"].n_pseudo_experiments.iloc[0])
    half = 2 * np.sqrt(NOMINAL * (1 - NOMINAL) / n)
    with rp.context():
        fig, ax = plt.subplots(figsize=cfg["fig_in"])
        ax.axvspan(NOMINAL - half, NOMINAL + half, color="0.9", zorder=0, lw=0)
        ax.axvline(NOMINAL, color="black", ls="--", lw=rp.REF_LINE_WIDTH, zorder=1)
        for y, arm in enumerate(order):
            for xi in cfg["xis"]:
                r = tab[(tab.arm == arm) & (tab.xi_true == str(xi))].iloc[0]
                ax.errorbar(r.coverage, y + off[xi], xerr=r.coverage_binomial_err, fmt=marker[str(xi)],
                            color=color[arm], ms=9, elinewidth=2.0, capsize=4, capthick=2.0, zorder=3)
        ax.set_yticks(range(len(order)), [labels[a] for a in order])
        for t, arm in zip(ax.get_yticklabels(), order):
            t.set_color("black" if arm == "target" else color[arm])
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_xlim(*cfg["xlim"])
        ax.set_xlabel("Coverage of the true $\\xi$ (68.27% intervals)")
        rp.style_axis(ax)
        ax.tick_params(axis="y", which="both", left=False)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}")
        handles = [Line2D([], [], marker=marker[str(x)], ls="", color="0.3", ms=9) for x in cfg["xis"]]
        handles.append(Line2D([], [], color="black", ls="--", lw=rp.REF_LINE_WIDTH))
        ax.legend(handles, [f"$\\xi$ = {x}" for x in cfg["xis"]] + ["Nominal"], loc="lower center",
                  bbox_to_anchor=(0.5, 1.0), ncol=4, handlelength=1.6)
        written = savefig(fig, out, cfg["stem"], formats)
        plt.close(fig)

    caption = f"""
**Question.** Are the smaller unfolded uncertainties after post-training still honest, i.e. do the 68% intervals
contain the true parameter of interest at the nominal rate?

**Caption.** Coverage of the true ξ by the 68.27% intervals ξ̂ ± σ, for three true values (markers), in the
synthetic problem. Each point uses {n} independent pseudo-experiments of 50,000 events, unfolded by
response-matrix inversion; σ combines the Poisson uncertainty and the statistical uncertainty of the response
matrix. Error bars: binomial; dashed line: nominal 68.27%; grey band: acceptance region ±2 binomial standard
deviations around nominal, fixed before the test. Distribution-level, event-level and combined are the three
DGPO preferences; target distribution: exact posterior. One training run, policy step 15,000.
"""
    inputs = {p.name: sha256(p) for p in sorted(repo_path(cfg["data_dir"]).glob("fresh-coverage-step15000-*.json"))}
    write_outputs(out, tables={"source-table.csv": tab}, caption=caption,
                  provenance={"inputs": inputs, "policy_step": 15000, "nominal": NOMINAL,
                              "interval": "xi_hat +- hypot(sigma_stat, sigma_resp)"})
    return written
