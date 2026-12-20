"""ttbar: does DGPO move the predicted neutrinos and reconstructed top mass toward the MC reference?

Same panels, bins and normalization as ml_pipeline scripts/evaluate_ttbar_four_arm_cache.py::plot_distributions
(step histograms, density over the displayed range, two legs merged, MC reference dashed black), drawn from
per-event values frozen in data/ttbar/distributions/ttbar-distribution-events.npz.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures.common import figsize, repo_path, savefig, sha256, write_outputs
from styles.style import METHOD_COLORS, METHOD_LINESTYLES, METHOD_PRETTY, TTBAR_DIST_LABELS

OBS = ["nu_pt", "nu_eta", "nu_phi", "top_mass"]
DENSITY_UNIT = {"nu_pt": r" [GeV$^{-1}$]", "nu_eta": "", "nu_phi": r" [rad$^{-1}$]", "top_mass": r" [GeV$^{-1}$]"}
# arm name in the method-comparison histogram table, for the count reconciliation
CHECK_ARM = {"pretrained": "dgpo0", "dgpo": "nominal"}


def edges_for(spec):
    lo, hi, n = spec
    return np.linspace(lo, hi, n + 1)


def metrics(values, ref, var, edges):
    d = values - ref
    if var == "nu_phi":
        d = (d + np.pi) % (2 * np.pi) - np.pi
    c = np.histogram(values, edges)[0].astype(float)
    r = np.histogram(ref, edges)[0].astype(float)
    return dict(mae=float(np.abs(d).mean()), rmse=float(np.sqrt(np.mean(d ** 2))),
                display_range_tv=float(0.5 * np.abs(c / c.sum() - r / r.sum()).sum()),
                outside_display=int(((values < edges[0]) | (values > edges[-1])).sum()))


def make(cfg, style, out_root, formats):
    z = np.load(repo_path(cfg["data"]))
    out = out_root / cfg["out"]
    events = z["mc_nu_pt"].shape[0]
    check = pd.read_csv(repo_path(cfg["check_counts"]))
    rows, summ, edge_moves = [], [], {}
    with style.context():
        fig, axes = plt.subplots(2, 2, figsize=figsize(cfg["width_mm"], cfg["height_mm"]), layout="constrained")
        for ax, var in zip(axes.flat, OBS):
            native = edges_for(cfg["bins"][var])                      # reconciliation bins (saved tables)
            edges = edges_for(cfg.get("plot_bins", cfg["bins"])[var])  # drawn bins
            ref = z[f"mc_{var}"].reshape(-1).astype(float)
            ax.hist(ref, bins=edges, histtype="step", density=True, color=METHOD_COLORS["mc"],
                    ls=METHOD_LINESTYLES["mc"], lw=1.3, label="MC neutrino")
            counts = {"mc": np.histogram(ref, edges)[0]}
            for arm in cfg["arms"]:
                method = cfg["arm_method"][arm]
                v = z[f"{arm}_{var}"].reshape(-1).astype(float)
                assert np.isfinite(v).all()
                ax.hist(v, bins=edges, histtype="step", density=True, color=METHOD_COLORS[method],
                        lw=1.1, label=METHOD_PRETTY[method])
                counts[arm] = np.histogram(v, edges)[0]
                ncounts = np.histogram(v, native)[0]
                nmc = np.histogram(ref, native)[0]
                # reconcile with the saved native-bin counts of the method comparison
                saved = check[(check.protocol == "native") & (check.arm == CHECK_ARM[arm]) & (check.observable == var)]
                saved = saved[np.isfinite(saved.low) & np.isfinite(saved.high)].sort_values("low")
                np.testing.assert_allclose(saved.low, native[:-1], atol=1e-6)
                # identical except single events sitting on a bin edge (float32 vs float64 mass in the two
                # pipelines): allow |diff| <= 1 per bin, equal totals; record the count of moved events
                diff = saved.model_count.values - ncounts
                assert np.abs(diff).max() <= 1 and diff.sum() == 0, f"{arm} {var} counts differ"
                dmc = saved.mc_count.values - nmc
                assert np.abs(dmc).max() <= 1 and dmc.sum() == 0, f"mc {var} counts differ"
                edge_moves[f"{arm}:{var}"] = int(np.abs(diff).sum() // 2)
                edge_moves[f"mc:{var}"] = int(np.abs(dmc).sum() // 2)
                summ.append(dict(observable=var, arm=arm, method=METHOD_PRETTY[method], **metrics(v, ref, var, native)))
            for i in range(len(edges) - 1):
                rows.append(dict(observable=var, bin_low=edges[i], bin_high=edges[i + 1],
                                 **{f"{k}_counts": int(c[i]) for k, c in counts.items()}))
            ax.set_xlim(edges[0], edges[-1])
            ax.set_xlabel(TTBAR_DIST_LABELS[var])
            ax.set_ylabel("Density" + DENSITY_UNIT[var])
            ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%g"))
            if var == "nu_phi":   # nearly flat: zoom so the shape differences are visible
                tops = [np.histogram(z[f"{k}_{var}"].reshape(-1), edges, density=True)[0] for k in ["mc", *cfg["arms"]]]
                lo, hi = min(t.min() for t in tops), max(t.max() for t in tops)
                ax.set_ylim(lo - 0.25 * (hi - lo), hi + 0.25 * (hi - lo))
        from matplotlib.lines import Line2D
        keys = [cfg["arm_method"][a] for a in cfg["arms"]] + ["mc"]
        handles = [Line2D([], [], color=METHOD_COLORS[k], ls=METHOD_LINESTYLES[k], lw=1.3 if k == "mc" else 1.1)
                   for k in keys]
        labels = [METHOD_PRETTY[k] if k != "mc" else "MC neutrino" for k in keys]
        fig.legend(handles, labels, loc="outside upper center", ncol=3, handlelength=2.2)
        written = savefig(fig, out, "ttbar-neutrino-top-mass-distributions", formats)
        plt.close(fig)

    summ = pd.DataFrame(summ)
    m = summ.set_index(["observable", "arm"])
    pb = ", ".join(f"{k} {(v[1]-v[0])/v[2]:.3g}" for k, v in cfg.get("plot_bins", cfg["bins"]).items())
    caption = f"""
**Question.** Does DGPO move the predicted neutrinos and the reconstructed top mass toward the MC reference?

**Caption.** Normalized distributions of neutrino and antineutrino $p_T$, η and φ (both legs merged) and of the
reconstructed top and antitop mass, for the pretrained model and {METHOD_PRETTY['dgpo_hybrid']} at policy step
{cfg['dgpo_step']:,}. Dashed black: MC neutrinos; for the mass, the same reconstructed b jet and lepton combined
with the MC neutrino (not the parton-level top mass). {events:,} events from the 70% evaluation subset after the original TT2L selection, raw
K = 1 / DDIM 20, one draw per event; pretrained is the matched epoch-115 step-0 draw. Each histogram is normalized
over the displayed range; drawn bins: {pb}. TV and counts are reconciled on the original nu2flow bins (pT 5 GeV, η 0.4, φ π/8, mass 2.8 GeV). No uncertainty
bands are drawn. Event-wise mean absolute error to the MC reference (pretrained → DGPO): $p_T$
{m.loc[('nu_pt','pretrained'),'mae']:.2f} → {m.loc[('nu_pt','dgpo'),'mae']:.2f} GeV, η
{m.loc[('nu_eta','pretrained'),'mae']:.3f} → {m.loc[('nu_eta','dgpo'),'mae']:.3f}, φ
{m.loc[('nu_phi','pretrained'),'mae']:.3f} → {m.loc[('nu_phi','dgpo'),'mae']:.3f} rad, top mass
{m.loc[('top_mass','pretrained'),'mae']:.2f} → {m.loc[('top_mass','dgpo'),'mae']:.2f} GeV. Out-of-range counts are in
`metrics.csv`.
"""
    write_outputs(out, tables={"source-table.csv": pd.DataFrame(rows), "metrics.csv": summ}, caption=caption,
                  provenance={"style_source":"scripts/evaluate_ttbar_four_arm_cache.py::plot_distributions", "subset":"evaluation", "inputs": {cfg["data"]: sha256(repo_path(cfg["data"])),
                                         cfg["check_counts"]: sha256(repo_path(cfg["check_counts"]))},
                              "events": int(events), "dgpo_step": cfg["dgpo_step"],
                              "edge_events_vs_method_comparison_histograms": edge_moves})
    return written
