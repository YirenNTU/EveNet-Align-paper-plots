"""Offset fidelity and calibrated spin precision relative to fine-tuned EveNet."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures.common import figsize, repo_path, savefig, sha256, write_outputs


def make(cfg, style, out_root, formats):
    root = repo_path(cfg["data"])
    meta = json.loads((root / "provenance.json").read_text())
    for name, digest in meta["table_sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Unexpected digest for {name}")
    offsets = pd.read_csv(root / "offsets.csv").set_index(["leg", "metric"])
    offsets = offsets.loc[[(l, k) for l in "ab" for k in ("theta", "phi")]]
    gains = pd.read_csv(root / "precision.csv")
    assert (gains.reference == "EveNet287").all()
    np.testing.assert_allclose(gains.se, np.hypot(gains.se_toy, gains.se_mc))
    gains = gains.set_index(["method", "group"]).sort_index()
    angles = [rf"$\Delta{a}(\tau_{l})$" for l in "AB" for a in (r"\theta", r"\phi")]
    with style.context():
        fig, axes = plt.subplots(1, 2, figsize=figsize(180, 72), gridspec_kw={"width_ratios": [1.2, 1]})
        fig.subplots_adjust(left=.095, right=.984, bottom=.18, top=.76, wspace=.37)
        for i, (title, labels, xl, ticks, xlabel) in enumerate([
                ("(a)  Distribution fidelity", angles, (-36, 101), np.arange(-20, 101, 20), r"Reduction in $W_1$ [%]"),
                ("(b)  Measurement precision", [r"$B_i^{A,B}$", r"$C_{ij}$", "All 15"], (-.15, 5.25), range(6),
                 "Reduction in calibrated uncertainty [%]")]):
            ax = axes[i]
            y = np.arange(len(labels))[::-1]
            ax.set_title(title, loc="left", weight="bold")
            ax.axvline(0, color=".5", ls="--", lw=.75)
            for row in y[:-1]:
                ax.axhline(row - .5, color=".89", lw=.6)
            for method, field, dy in [("DGPO7500", "combined", .155), ("Oracle3000", "oracle", -.155)]:
                name, color, marker = cfg["arms"][method]
                if i == 0:
                    values, errors = offsets[field + "_reduction_pct"], offsets[field + "_se_pp"]
                    np.testing.assert_allclose(values, 100 * (1 - offsets[field + "_mrad"] / offsets.evenet_mrad))
                else:
                    group = gains.loc[method].loc[["B", "C", "all"]]
                    values, errors = group.adjusted, group.se
                ax.errorbar(values, y + dy, xerr=errors, fmt=marker, color=color, ms=3, capsize=1.5, lw=1, label=name)
                for row, v, e in zip(y + dy, values, errors):
                    sign = -1 if v < 0 else 1
                    ax.annotate(f"{v:.{i+1}f}".replace("-", "−"), (v + sign*e, row), xytext=(3*sign, 0),
                                textcoords="offset points", ha="right" if v < 0 else "left",
                                va="center", fontsize=6.5, color=color)
            ax.set(xlim=xl, ylim=(-.5, len(y)-.5), yticks=y, yticklabels=labels, xticks=ticks, xlabel=xlabel)
            ax.tick_params(axis="y", length=0)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2)
        out = out_root / cfg["out"]
        written = savefig(fig, out, "ztautau-fidelity-precision", formats)
        plt.close(fig)
    caption = """Both checkpoints are compared with fine-tuned EveNet on the same held-out events.
(a) Percentage reduction in full-range unbinned W1 to MC for the predicted angular offsets. Negative values indicate
larger distances. Bars give the standard deviation across 20 paired event bootstraps.
(b) Mean percentage reduction in the standard deviation of the estimates across 5,000 paired nominal
pseudo-experiments after calibrating each model separately. Errors combine paired toy bootstrap and source MC
jackknife terms with fixed templates and responses. The checkpoints differ in training length."""
    write_outputs(out, tables={"offsets.csv": offsets.reset_index(), "precision.csv": gains.reset_index()},
                  caption=caption, provenance={**meta, "config": cfg})
    return written
