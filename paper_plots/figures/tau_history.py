"""Ztautau: how do the spin-observable uncertainties evolve during DGPO training?

Reduction of the forward-fit uncertainty relative to the pretrained (epoch-287) fit for the six polarizations
B^{A,B}_{n,r,k}, the nine spin correlations C_ij and the legacy concurrence (uncertainty and sensitivity C/sigma_down).
Grids for the paper body plus one 88 mm PNG per quantity.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.common import (annotate_final, clean_ticks, figsize, padded_limits, repo_path, savefig, select_steps, sha256,
                            write_outputs, zero_line)
from styles.style import METHOD_COLORS, METHOD_PRETTY, TAU_B, TAU_C, tau_label

XLABEL = r"Policy optimizer step [$10^3$]"


def load(cfg) -> pd.DataFrame:
    h = pd.read_csv(repo_path(cfg["data"])).sort_values("global_step")
    assert h.global_step.is_unique and h.global_step.iloc[0] == 0
    steps = select_steps(h.global_step, cfg["step_stride"], cfg["include_last"])
    h = h[h.global_step.isin(steps)].reset_index(drop=True)
    base = h.iloc[0]
    out = pd.DataFrame({"step": h.global_step})
    for q in TAU_B + TAU_C:
        out[f"sigma_{q}"] = h[f"sigma_{q}"]
        out[f"reduction_pct_{q}"] = 100 * (1 - h[f"sigma_{q}"] / base[f"sigma_{q}"])
    # legacy concurrence: sigma = (|up| + |down|)/2, sensitivity = C / sigma_down
    np.testing.assert_allclose(h.concurrence_uncertainty, 0.5 * (h.concurrence_err_up + h.concurrence_err_down), atol=1e-12)
    np.testing.assert_allclose(h.concurrence_sensitivity, h.concurrence_value / h.concurrence_err_down, rtol=1e-12)
    out["concurrence_value"] = h.concurrence_value
    out["concurrence_uncertainty"] = h.concurrence_uncertainty
    out["concurrence_sensitivity"] = h.concurrence_sensitivity
    out["reduction_pct_concurrence_uncertainty"] = 100 * (1 - h.concurrence_uncertainty / base.concurrence_uncertainty)
    out["gain_pct_concurrence_sensitivity"] = 100 * (h.concurrence_sensitivity / base.concurrence_sensitivity - 1)
    return out


def _panel(ax, t, col, color, title):
    zero_line(ax)
    ax.plot(t.step / 1000, t[col], color=color)
    ax.set_xlim(0, t.step.max() / 1000)
    ax.set_title(title)
    annotate_final(ax, t[col].iloc[-1], loc="upper left")
    clean_ticks(ax)


def _legend(fig, color, label):
    handles = [Line2D([], [], color="black", ls="--", lw=0.8), Line2D([], [], color=color)]
    fig.legend(handles, [METHOD_PRETTY["pretrained"], label], loc="outside upper center", ncol=2, handlelength=2.2)


def _grid(t, quantities, shape, cols, ylabel, cfg, color, label, out, stem, formats):
    nrow, ncol = shape
    fig, axes = plt.subplots(nrow, ncol, sharex=True, sharey=cfg["share_y"], layout="constrained",
                             figsize=figsize(cfg["grid_width_mm"], cfg["grid_row_height_mm"] * nrow + 8))
    ylim = padded_limits(t[cols].to_numpy())
    for ax, q, col in zip(np.ravel(axes), quantities, cols):
        _panel(ax, t, col, color, tau_label(q) if "_" in q and q[0] in "BC" else q)
        if cfg["share_y"]:
            ax.set_ylim(*ylim)
    for ax in np.atleast_2d(axes)[-1]:
        ax.set_xlabel(XLABEL)
    for ax in np.atleast_2d(axes)[:, 0]:
        ax.set_ylabel(ylabel)
    _legend(fig, color, label)
    paths = savefig(fig, out, stem, formats)
    plt.close(fig)
    return paths


def make(cfg, style, out_root, formats):
    t = load(cfg)
    out = out_root / cfg["out"]
    color, label = METHOD_COLORS[cfg["method"]], cfg["dgpo_label"]
    red = "Uncertainty\nreduction [%]"
    written = []
    with style.context():
        if cfg["grids"]:
            written += _grid(t, TAU_B, (2, 3), [f"reduction_pct_{q}" for q in TAU_B], red, cfg, color, label,
                             out, "ztautau-polarization-uncertainty-history", formats)
            written += _grid(t, TAU_C, (3, 3), [f"reduction_pct_{q}" for q in TAU_C], red, cfg, color, label,
                             out, "ztautau-spin-correlation-uncertainty-history", formats)
            fig, axes = plt.subplots(2, 1, sharex=True, layout="constrained",
                                     figsize=figsize(cfg["single_width_mm"], 2 * cfg["single_height_mm"] - 10))
            _panel(axes[0], t, "reduction_pct_concurrence_uncertainty", color, "Concurrence uncertainty")
            axes[0].set_ylabel(red)
            _panel(axes[1], t, "gain_pct_concurrence_sensitivity", color,
                   r"Concurrence sensitivity $C/\sigma_{\downarrow}$")
            axes[1].set_ylabel("Sensitivity\ngain [%]")
            axes[1].set_xlabel(XLABEL)
            for ax in axes:
                ax.set_ylim(*padded_limits(t[["reduction_pct_concurrence_uncertainty",
                                              "gain_pct_concurrence_sensitivity"]].to_numpy()))
            _legend(fig, color, label)
            written += savefig(fig, out, "ztautau-concurrence-history", formats)
            plt.close(fig)
        if cfg["singles"]:
            singles = [(q, f"reduction_pct_{q}", ("Polarization " if q[0] == "B" else "Spin correlation ") + tau_label(q), red)
                       for q in TAU_B + TAU_C]
            singles += [("concurrence_uncertainty", "reduction_pct_concurrence_uncertainty", "Concurrence uncertainty", red),
                        ("concurrence_sensitivity", "gain_pct_concurrence_sensitivity",
                         r"Concurrence sensitivity $C/\sigma_{\downarrow}$", "Sensitivity\ngain [%]")]
            ylim_bc = padded_limits(t[[f"reduction_pct_{q}" for q in TAU_B + TAU_C]].to_numpy())
            for q, col, title, ylabel in singles:
                fig, ax = plt.subplots(figsize=figsize(cfg["single_width_mm"], cfg["single_height_mm"]),
                                       layout="constrained")
                _panel(ax, t, col, color, title)
                if cfg["share_y"] and q[0] in "BC" and "_" in q:
                    ax.set_ylim(*ylim_bc)
                else:
                    ax.set_ylim(*padded_limits(t[col]))
                ax.set_xlabel(XLABEL); ax.set_ylabel(ylabel)
                ax.legend([Line2D([], [], color="black", ls="--", lw=0.8), Line2D([], [], color=color)],
                          [METHOD_PRETTY["pretrained"], label], loc="lower center", bbox_to_anchor=(0.5, 1.0),
                          ncol=2, handlelength=2.0, borderaxespad=0.2, columnspacing=1.5)
                ax.set_title(title, pad=14)
                written += savefig(fig, out / "single", f"ztautau-history-{q}", formats)
                plt.close(fig)

    last = t.iloc[-1]
    fmt = lambda qs: ", ".join(f"{q.replace('_', '')} {last[f'reduction_pct_{q}']:+.1f}%" for q in qs)
    caption = f"""
**Question.** How do the Z→ττ spin-observable uncertainties change as DGPO trains?

**Caption.** Reduction of the fitted uncertainty, 100 [1 − σ(step)/σ(pretrained)], for the six polarization
coefficients $B^{{A,B}}_{{n,r,k}}$ and the nine spin-correlation coefficients $C_{{ij}}$ (i, j ∈ {{n, r, k}}), one
signal-only Asimov forward fit every {cfg['step_stride']} policy-optimizer steps from 0 to {int(t.step.max()):,}
(latest completed fit). Z→ττ full-validation sample, 595,012 events, raw K = 1 / DDIM 20. Pinned original exporter,
response builder and likelihood: 16 channels, ten angular bins on [−1, 1]. Pretrained = the historical epoch-287
full-validation fit (dashed zero line). σ is the mean of the |up| and |down| fit errors (SciPy curvature fallback
after a MINOS request, not a profile interval); the response is fixed and response-MC statistics are not included.
Corner label = value at step {int(t.step.max()):,}. Polarizations: {fmt(TAU_B)}. Spin correlations: {fmt(TAU_C)}.
Concurrence panels: legacy processor concurrence from independent marginal fits; top, reduction of
σ_C = (σ↑ + σ↓)/2 ({last.reduction_pct_concurrence_uncertainty:+.1f}%); bottom, gain in C/σ↓
({last.gain_pct_concurrence_sensitivity:+.1f}%). The Asimov central value is {last.concurrence_value:.2f} at every step by
construction. The epoch-287 density matrix is not positive semidefinite and the joint covariance is missing, so the
concurrence panels are diagnostics, not a physical entanglement or significance claim. No bands are drawn.
"""
    write_outputs(out, tables={"source-table.csv": t}, caption=caption,
                  provenance={"inputs": {cfg["data"]: sha256(repo_path(cfg["data"]))},
                              "steps": [int(s) for s in t.step]})
    return written
