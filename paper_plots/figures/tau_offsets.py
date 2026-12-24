"""Ztautau: does DGPO bring the predicted tau angular offsets closer to the MC target?

Four panels (tau_A / tau_B x delta-theta / delta-phi), each with a ratio-to-MC panel. Histograms are the saved
80-bin counts over +-0.2 rad (data/ztautau/offsets/histograms.npz); densities are normalized to all events,
including those outside the displayed range.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figures.common import figsize, repo_path, savefig, sha256, write_outputs
from styles.style import METHOD_COLORS, METHOD_PRETTY

LEGS = {"a": r"\tau_A", "b": r"\tau_B"}
ANGLES = {"theta": r"\Delta\theta", "phi": r"\Delta\phi"}


def draw_offsets(cfg, style, out, formats, stem="ztautau-angular-offsets"):
    """Render normalized densities and MC ratios for the selected checkpoints."""
    z = np.load(repo_path(cfg["data"]))
    scale = 1000.0 if cfg["unit"] == "mrad" else 1.0
    edges = z["edges_1d"] * scale
    width = np.diff(edges)
    arms = cfg["arms"]
    legend_options = cfg.get("legend_options", {"handlelength": 2.2})
    names, colors = cfg["labels"], cfg["colors"]
    rows = []
    with style.context():
        fig = plt.figure(figsize=figsize(cfg["width_mm"], cfg["height_mm"]), layout="constrained")
        outer = fig.add_gridspec(2, 2)
        for r, leg in enumerate(LEGS):
            for c, ang in enumerate(ANGLES):
                inner = outer[r, c].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.05)
                ax, rax = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
                mc = z[f"mc_{leg}_{ang}"].astype(float)
                n_mc = mc.sum() + float(z[f"mc_{leg}_{ang}_outside"])
                if "events" in cfg:
                    assert n_mc == cfg["events"]
                mc_d = mc / (n_mc * width)
                ax.stairs(mc_d, edges, color=METHOD_COLORS["mc"], ls="--", lw=1.2, zorder=3, baseline=None)
                rel_err = np.where(mc > 0, 1 / np.sqrt(np.maximum(mc, 1)), np.nan)
                rax.fill_between(edges, np.r_[1 - rel_err, 1 - rel_err[-1]], np.r_[1 + rel_err, 1 + rel_err[-1]],
                                 step="post", color="#D9D9D9", lw=0)
                rax.axhline(1, color="black", ls="--", lw=0.8)
                rec = {f"bin_low_{cfg['unit']}": edges[:-1], f"bin_high_{cfg['unit']}": edges[1:], "mc_counts": mc}
                for key in arms:
                    h = z[f"{key}_{leg}_{ang}"].astype(float)
                    n = h.sum() + float(z[f"{key}_{leg}_{ang}_outside"])
                    assert n == n_mc, "arms must be normalized to the same event count"
                    d = h / (n * width)
                    ax.stairs(d, edges, color=colors[key], lw=1.0, baseline=None)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ratio = np.where(mc > 0, d / mc_d, np.nan)
                    rax.stairs(ratio, edges, color=colors[key], lw=1.0, baseline=None)
                    rec[f"{key}_counts"] = h
                rows.append(pd.DataFrame(rec).assign(leg=leg, angle=ang))
                ax.set_xlim(edges[0], edges[-1])
                rax.set_xlim(edges[0], edges[-1])
                rax.set_ylim(*cfg["ratio_ylim"])
                if cfg["log_y"]:
                    ax.set_yscale("log")
                ax.tick_params(labelbottom=False)
                ax.set_ylabel(f"Density [{cfg['unit']}$^{{-1}}$]")
                rax.set_ylabel("Ratio to MC")
                rax.set_xlabel(rf"${ANGLES[ang]}\,({LEGS[leg]})$ [{cfg['unit']}]")
        keys = list(arms)
        handles = [Line2D([], [], color=colors[k], lw=1.2) for k in keys] + \
                  [Line2D([], [], color="black", ls="--", lw=1.2), Patch(color="#D9D9D9")]
        labels = [names[k] for k in keys] + ["MC target", "MC stat. uncertainty"]
        fig.legend(handles, labels, loc="outside upper center", ncol=len(handles), **legend_options)
        written = savefig(fig, out, stem, formats)
        plt.close(fig)

    z.close()
    return written, pd.concat(rows, ignore_index=True)


def make(cfg, style, out_root, formats):
    labels = {key: cfg["dgpo_label"] if method.startswith("dgpo") else METHOD_PRETTY[method]
              for key, method in cfg["arms"].items()}
    colors = {key: METHOD_COLORS[method] for key, method in cfg["arms"].items()}
    written, source = draw_offsets(dict(cfg, labels=labels, colors=colors), style, out_root / cfg["out"], formats)
    w1 = pd.read_csv(repo_path(cfg["w1"]))
    w1t = "; ".join(f"τ_{r.leg.upper()} {'Δθ' if r.metric == 'theta' else 'Δφ'} {r.w1_pretrained_mrad:.2f} → "
                    f"{r.w1_dgpo_mrad:.2f} mrad" for r in w1[w1.metric != "joint_sliced"].itertuples())
    caption = f"""
**Question.** Does DGPO bring the predicted τ angular offsets closer to the MC target?

**Caption.** Distributions of the angular offsets Δθ and Δφ between the τ direction and its reconstructed visible
decay products, for both τ leptons, on the 595,012-event Z→ττ full-validation sample (raw K = 1 / DDIM 20, one draw
per event). Dashed black: MC target (MC τ direction minus reconstructed visible direction, Δφ wrapped). Pretrained =
epoch-287 model; {cfg['dgpo_label']} = policy step 17,000. Densities are normalized to all events, including those
outside the displayed ±200 mrad; 80 bins. Lower panels: ratio to the MC target; grey band: MC statistical
uncertainty (1/√N per bin). Unbinned Wasserstein-1 distance to MC (pretrained → {cfg['dgpo_label']}): {w1t}.
"""
    write_outputs(out_root / cfg["out"], tables={"source-table.csv": source}, caption=caption,
                  provenance={"inputs": {cfg["data"]: sha256(repo_path(cfg["data"])), cfg["w1"]: sha256(repo_path(cfg["w1"]))}})
    return written
