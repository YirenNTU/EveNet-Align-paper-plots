"""ttbar: how does the unfolded uncertainty change during DGPO training?

One PNG per observable. y = median over the 16 joint (m_tt, X) bins of the per-bin reduction
100 [1 - sigma(step) / sigma(pretrained)], native nu2flow RooUnfoldSvd (kreg=7, Hunfold(2)).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures.common import (annotate_final, clean_ticks, figsize, padded_limits, repo_path, savefig, select_steps,
                            sha256, write_outputs, zero_line)
from matplotlib.lines import Line2D

from styles.style import METHOD_COLORS, METHOD_PRETTY, TTBAR_UNFOLD_LABELS


def load(cfg) -> pd.DataFrame:
    pb = pd.read_csv(repo_path(cfg["data"]))
    # recompute every per-bin reduction from the saved sigmas, then take the median
    pb["reduction_recomputed"] = 100.0 * (1.0 - pb["sigma"] / pb["baseline_sigma"])
    np.testing.assert_allclose(pb["reduction_recomputed"], pb["reduction_percent"], atol=1e-9)
    assert (pb.groupby(["observable", "step"]).size() == 16).all(), "expected 16 joint bins per step"
    base = pb[pb.step == 0].set_index(["observable", "bin"])["sigma"]
    np.testing.assert_allclose(base.values, pb[pb.step == 0].set_index(["observable", "bin"])["baseline_sigma"].values)
    med = (pb.groupby(["observable", "step"])
             .agg(median_reduction_pct=("reduction_recomputed", "median"),
                  bins_improved=("reduction_recomputed", lambda r: int((r > 0).sum())),
                  min_bin_reduction_pct=("reduction_recomputed", "min"),
                  max_bin_reduction_pct=("reduction_recomputed", "max"))
             .reset_index())
    summary = pd.read_csv(repo_path(cfg["summary"]))
    chk = med.merge(summary, on=["observable", "step"])
    assert len(chk) == len(med), "summary table does not cover every step"
    np.testing.assert_allclose(chk["median_reduction_pct"], chk["reduction_percent"], atol=1e-10)
    steps = select_steps(med.step, cfg["step_stride"], cfg["include_last"])
    return med[med.step.isin(steps) & med.observable.isin(cfg["observables"])].sort_values(["observable", "step"])


def make(cfg, style, out_root, formats):
    tab = load(cfg)
    out = out_root / cfg["out"]
    color, label = METHOD_COLORS[cfg["method"]], METHOD_PRETTY[cfg["method"]]
    ylim = cfg["y_lim"] or (padded_limits(tab.median_reduction_pct) if cfg["share_y"] else None)
    written = []
    with style.context():
        for obs in cfg["observables"]:
            t = tab[tab.observable == obs]
            fig, ax = plt.subplots(figsize=figsize(cfg["width_mm"], cfg["height_mm"]), layout="constrained")
            zero_line(ax, label=METHOD_PRETTY["pretrained"])
            ax.plot(t.step / 1000, t.median_reduction_pct, color=color, label=label)
            point = t[t.step == cfg["dgpo_step"]]
            ax.scatter(point.step/1000,point.median_reduction_pct,marker="*",color=color,edgecolor="black",linewidth=.45,s=80,zorder=4)
            ax.set_xlim(0, t.step.max() / 1000)
            ax.set_ylim(*(ylim or padded_limits(t.median_reduction_pct)))
            ax.set_title(TTBAR_UNFOLD_LABELS[obs])
            ax.set_xlabel(r"Policy optimizer step [$10^3$]")
            ax.set_ylabel("Unfolded uncertainty\nreduction [%]")
            annotate_final(ax, point.median_reduction_pct.item(), loc="upper left")
            if cfg["show_legend"]:
                ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=2.0,
                          borderaxespad=0.2, columnspacing=1.5)
                ax.set_title(TTBAR_UNFOLD_LABELS[obs], pad=14)
            clean_ticks(ax)
            written += savefig(fig, out, f"ttbar-unfolded-uncertainty-history-{obs}", formats)
            plt.close(fig)

        if cfg.get("grid", True):
            # all observables as small panels on one figure, shared axes; the spare cell holds the legend
            obs = cfg["observables"]
            nrow, ncol = cfg["grid_shape"]
            fig, axes = plt.subplots(nrow, ncol, sharex=True, sharey=True, layout="constrained",
                                     figsize=figsize(cfg["grid_width_mm"], cfg["grid_row_height_mm"] * nrow))
            axes = np.ravel(axes)
            for ax, o in zip(axes, obs):
                t = tab[tab.observable == o]
                zero_line(ax)
                ax.plot(t.step / 1000, t.median_reduction_pct, color=color)
                point = t[t.step == cfg["dgpo_step"]]
                ax.scatter(point.step/1000,point.median_reduction_pct,marker="*",color=color,edgecolor="black",linewidth=.45,s=60,zorder=4)
                ax.set_xlim(0, tab.step.max() / 1000)
                ax.set_ylim(*(ylim or padded_limits(tab.median_reduction_pct)))
                ax.set_title(TTBAR_UNFOLD_LABELS[o])
                annotate_final(ax, point.median_reduction_pct.item(), loc="upper left")
                clean_ticks(ax)
            for i, ax in enumerate(axes):
                if i >= len(obs):
                    ax.axis("off")
                if i % ncol == 0:
                    ax.set_ylabel("Unfolded uncertainty\nreduction [%]")
                if i + ncol >= len(obs) and i < len(obs):
                    ax.set_xlabel(r"Policy optimizer step [$10^3$]")
                    ax.xaxis.set_tick_params(labelbottom=True)
            handles = [Line2D([], [], color="black", ls="--", lw=0.8), Line2D([], [], color=color)]
            labels = [METHOD_PRETTY["pretrained"], label]
            if len(axes) > len(obs):
                axes[-1].legend(handles, labels, loc="center", handlelength=2.2, frameon=False)
            else:
                fig.legend(handles, labels, loc="outside upper center", ncol=2, handlelength=2.2)
            written += savefig(fig, out, "ttbar-unfolded-uncertainty-history-grid", formats)
            plt.close(fig)

    steps = sorted(tab.step.unique())
    final = tab[tab.step == cfg["dgpo_step"]].set_index("observable")["median_reduction_pct"]
    caption = f"""
**Question.** How does the unfolded uncertainty change as DGPO trains?

**Caption.** Median over the 16 joint ($m_{{t\\bar t}}$, X) bins of the per-bin reduction
100 [1 − σ(step)/σ(pretrained)] of the unfolded-count uncertainty, for {label}
(70% classifier probability + 30% hard p4-winner reward, K = 6, classifier refit every 500 updates,
initialized from epoch 115). One point every {cfg['step_stride']} policy-optimizer steps from 0 to
{steps[-1]}. The star marks the selected step {cfg['dgpo_step']:,}.
Native nu2flow RooUnfoldSvd, original 4×4 bins, kreg = 7, Hunfold(2) errors; |Δφ_ℓℓ|/π is the absolute
wrapped angle in truth and both reconstruction branches. Raw K = 1 / DDIM 20 validation draws, 16,903 selection
events, 11,596 after the original TT2L selection. Pretrained = the matched epoch-115 step-0 draw of the same
run (dashed zero line). Positive = smaller uncertainty. Corner label = selection value at step {cfg['dgpo_step']:,}
({', '.join(f'{o} {final[o]:+.2f}%' for o in cfg['observables'])}). Response and measured histogram come from
the same events, response-MC statistics are not included, and no interval is shown on the reductions or on
step-to-step changes; each checkpoint is a separate stochastic draw. The `-grid` figure shows the same five
curves as small panels on a shared y axis.
"""
    write_outputs(out, tables={"source-table.csv": tab}, caption=caption,
                  provenance={"inputs": {cfg["data"]: sha256(repo_path(cfg["data"])),
                                         cfg["summary"]: sha256(repo_path(cfg["summary"]))},
                              "selected_step": cfg["dgpo_step"], "steps": [int(s) for s in steps]})
    return written
