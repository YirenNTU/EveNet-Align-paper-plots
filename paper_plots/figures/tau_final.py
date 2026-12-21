"""Matched holdout forward fits, independent of the validation trajectory."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures.common import figsize, repo_path, savefig, sha256, write_outputs
from styles.style import METHOD_COLORS, TAU_B, TAU_C, tau_label


def load(cfg):
    root = repo_path(cfg["data"])
    meta = json.loads((root / "provenance.json").read_text())
    lock = repo_path(cfg["lock"])
    selection = json.loads(lock.read_text())
    step = selection["step"]
    if (sha256(lock) != meta["selection_sha256"] or step != meta["candidate_step"]
            or selection["holdout_metrics_used"]
            or selection["checkpoint"].split("/")[-1] != meta["checkpoints"][f"step{step}"]):
        raise ValueError("Evaluation does not match the locked validation selection")
    for name, digest in meta["table_sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Unexpected holdout table digest for {name}")
    data = pd.read_csv(root / "endpoints.csv", float_precision="round_trip")
    if data.global_step.tolist() != [0, step]:
        raise ValueError("Expected epoch 287 followed by the selected checkpoint")
    np.testing.assert_allclose(data.concurrence_uncertainty,
                               .5 * (data.concurrence_err_up.abs() + data.concurrence_err_down.abs()))
    np.testing.assert_allclose(data.concurrence_sensitivity, data.concurrence_value / data.concurrence_err_down.abs())
    keys = ["sigma_" + q for q in TAU_B + TAU_C] + ["concurrence_uncertainty", "concurrence_sensitivity"]
    pre, dgpo = data[keys].to_numpy()
    ratio = dgpo / pre
    improvement = 100 * (1 - ratio)
    improvement[-1] *= -1  # higher sensitivity is better
    table = pd.read_csv(root / "source-table.csv", float_precision="round_trip")
    expected = pd.DataFrame({
        "quantity": [k.replace("sigma_C_", "sigma_C") for k in keys],
        "pretrained_epoch287": pre, f"dgpo_step{step}": dgpo,
        "dgpo_over_pretrained": ratio, "improvement_pct": improvement,
    })
    pd.testing.assert_frame_equal(table, expected, rtol=1e-12, atol=1e-12)
    return table.set_index("quantity"), meta


def panel(axes, rows, labels, ylabel, step, ticks):
    """Paired bars above DGPO/pretrained ratios, following tihsu's draw_panel."""
    top, bottom = axes
    x = np.arange(len(rows))
    width = .34 if len(rows) > 1 else .24
    for offset, col, method, label, hatch in [
        (-.5, "pretrained_epoch287", "pretrained", "Pretrained (epoch 287)", ""),
        (.5, f"dgpo_step{step}", "dgpo_hybrid", f"DGPO (step {step:,})", "///"),
    ]:
        top.bar(x + width * offset, rows[col], width, color=METHOD_COLORS[method],
                edgecolor="0.2", lw=.45, hatch=hatch, label=label)
    top.set_ylabel(ylabel)
    top.set_ylim(0, rows.iloc[:, :2].to_numpy().max() * 1.22)
    top.tick_params(axis="x", bottom=False, labelbottom=False)
    for pos, peak, gain in zip(x, rows.iloc[:, :2].max(axis=1), rows.improvement_pct):
        top.annotate(f"{gain:+.2f}%", (pos, peak), xytext=(0, 4), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7)
    bottom.axhline(1, ls="--", lw=.7, color="0.35")
    bottom.plot(x, rows.dgpo_over_pretrained, "o", ms=4, mfc="white", mec=METHOD_COLORS["dgpo_hybrid"])
    bottom.set_ylabel("Ratio")
    bottom.set_yticks(ticks)
    bottom.set_ylim(ticks[0] - .01, ticks[-1] + .01)
    bottom.set_xlim(-.5, len(x) - .5)
    bottom.set_xticks(x, labels)
    bottom.tick_params(axis="x", length=0)


def make(cfg, style, out_root, formats):
    table, meta = load(cfg)
    step = meta["candidate_step"]
    out = out_root / cfg["out"]
    written = []
    with style.context(), plt.rc_context({"hatch.linewidth": .5}):
        for name, quantities, ticks in [
            ("Cij", TAU_C, [.92, .96, 1.]), ("B", TAU_B, [.97, .985, 1.]), ("concurrence", None, None),
        ]:
            ncols = 1 if quantities else 2
            fig, axes = plt.subplots(2, ncols, squeeze=False, sharex="col", height_ratios=[3, 1],
                                     figsize=figsize(cfg["width_mm"] if quantities else 88, cfg["height_mm"]))
            fig.subplots_adjust(left=.09 if quantities else .16, right=.98, bottom=.11, top=.85,
                                hspace=.09, wspace=.82)
            if quantities:
                keys = ["sigma_" + q.replace("C_", "C") for q in quantities]
                panel(axes[:, 0], table.loc[keys], [tau_label(q) for q in quantities],
                      "Fit uncertainty", step, ticks)
            else:
                panel(axes[:, 0], table.loc[["concurrence_uncertainty"]], [r"$\sigma(\mathcal{C})$"],
                      "Uncertainty", step, [.94, .97, 1.])
                panel(axes[:, 1], table.loc[["concurrence_sensitivity"]], [r"$\mathcal{C}/\sigma_{-}$"],
                      "Sensitivity", step, [1., 1.03, 1.06])
            fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2,
                       columnspacing=1.3, handlelength=1.6)
            written.extend(savefig(fig, out, f"ztautau-{name}-final-improvement", formats))
            plt.close(fig)
    median = table.loc[["sigma_C" + q[-2:] for q in TAU_C], "improvement_pct"].median()
    caption = (
        f"Epoch 287 and DGPO step {step:,} on the same {meta['sampling']['events']:,} held-out events. "
        f"The median reduction across the nine spin-correlation uncertainties is {median:.2f}%. "
        "Bars show signal-only Asimov fits with fixed response. Points give DGPO divided by pretrained. "
        "Percentages give the relative reduction in uncertainty or increase in sensitivity. "
        "Legacy concurrence is diagnostic only. Both reconstructed density matrices have a negative "
        "eigenvalue and the fits provide no joint covariance."
    )
    write_outputs(out, tables={"source-table.csv": table.reset_index()}, caption=caption,
                  provenance={**meta, "median_Cij_reduction_pct": median, "config": cfg})
    return written
