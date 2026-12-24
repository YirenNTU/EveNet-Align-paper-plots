"""Offset fidelity and spin precision with the oracle alone or the combined reward."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures.common import figsize, repo_path, savefig, sha256, write_outputs
from figures.tau_offsets import draw_offsets
from figures.tau_reward_validation import draw_validation, load_comparison
from figures.tau_validation import RC


def summary_figure(models, offsets, gains):
    angles = [rf"$\Delta{a}(\tau_{leg})$" for leg in "AB" for a in (r"\theta", r"\phi")]
    groups = [r"$B_i^{A,B}$", r"$C_{ij}$", "All 15"]
    fig, axes = plt.subplots(1, 3, figsize=figsize(180, 74), gridspec_kw={"width_ratios": [1, 1.2, 1]})
    fig.subplots_adjust(left=.088, right=.986, bottom=.18, top=.78, wspace=.395)
    for i, (labels, limits, ticks, xlabel) in enumerate([
            (angles, (0, 3.83), range(4), r"$W_1$ to MC [mrad]"),
            (angles, (-49, 115), [-20, 0, 20, 40, 60, 80, 100], r"Reduction in $W_1$ [%]"),
            (groups, (-.15, 5.86), range(6), "Reduction in calibrated SD [%]")]):
        ax = axes[i]
        y = np.arange(len(labels))[::-1]
        ax.text(0, 1.045, f"({'abc'[i]})", transform=ax.transAxes, weight="bold")
        if i:
            ax.axvline(0, color=".5", ls="--", lw=.75)
        for row in y[:-1]:
            ax.axhline(row - .5, color=".89", lw=.6)
        for method, field, dy in [("EveNet287", "evenet", .285), ("Oracle3000", "oracle", 0),
                                  ("DGPO7500", "combined", -.285)]:
            name, color, marker = models[method]
            if i == 0:
                values = offsets[field + "_mrad"]
                errors = np.zeros(len(y))
            elif method == "EveNet287":
                continue
            elif i == 1:
                values, errors = offsets[field + "_reduction_pct"], offsets[field + "_se_pp"]
                np.testing.assert_allclose(values, 100 * (1 - offsets[field + "_mrad"] / offsets.evenet_mrad))
            else:
                group = gains.loc[method].loc[["B", "C", "all"]]
                values, errors = group.adjusted, group.se
            pos = y + (dy if i == 0 else (.16 if field == "oracle" else -.16))
            ax.errorbar(values, pos, xerr=errors if i else None, fmt=marker, color=color,
                        ms=3.4, capsize=1.6, lw=1, label=name)
            for row, v, e in zip(pos, values, errors):
                sign = -1 if v < 0 else 1
                ax.annotate(f"{v:.{(3, 1, 2)[i]}f}".replace("-", "−"), (v + sign*e, row),
                            xytext=(3*sign, 0), textcoords="offset points", ha="right" if v < 0 else "left",
                            va="center", fontsize=6.5, color=color)
        ax.set(xlim=limits, ylim=(-.5, len(y)-.5), yticks=y, yticklabels=labels,
               xticks=ticks, xlabel=xlabel)
        ax.tick_params(axis="y", length=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=8)
    return fig


def make(cfg, style, out_root, formats):
    root, out = repo_path(cfg["data"]), out_root / cfg["out"]
    meta = json.loads((root / "provenance.json").read_text())
    for name, digest in meta["table_sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Unexpected digest for {name}")
    offsets = pd.read_csv(root / "offsets.csv").set_index(["leg", "metric"])
    offsets = offsets.loc[[(leg, k) for leg in "ab" for k in ("theta", "phi")]]
    gains = pd.read_csv(root / "precision.csv")
    assert (gains.reference == "EveNet287").all()
    np.testing.assert_allclose(gains.se, np.hypot(gains.se_toy, gains.se_mc))
    gains = gains.set_index(["method", "group"]).sort_index()
    models = cfg["models"]
    stats, points, detail = load_comparison(root, models, gains)
    angular = dict(cfg["offsets"], events=meta["events"], data=cfg["data"] + "/offset_histograms.npz")
    angular["labels"] = {k: models[m][0] for k, m in angular["arms"].items()}
    angular["colors"] = {k: models[m][1] for k, m in angular["arms"].items()}
    written, counts = draw_offsets(angular, style, out, formats, "ztautau-reward-offsets")
    with style.context():
        fig = summary_figure(models, offsets, gains)
        written += savefig(fig, out, "ztautau-fidelity-precision", formats)
        plt.close(fig)
        with plt.rc_context({**RC, "savefig.dpi": min(style.dpi, 350)}):
            fig = draw_validation(cfg, meta, stats, points, detail)
            written += savefig(fig, out, "ztautau-reward-validation", formats)
            plt.close(fig)
    caption = (root / "CAPTION.md").read_text()
    write_outputs(out, tables={"offsets.csv": offsets.reset_index(), "precision.csv": gains.reset_index(),
                               "offset-histograms.csv": counts, "pulls-and-coverage.csv": stats.reset_index(),
                               "calibrated-points.csv": points, "coefficient-gains.csv": detail.reset_index()},
                  caption=caption, provenance={**meta, "config": cfg})
    return written
