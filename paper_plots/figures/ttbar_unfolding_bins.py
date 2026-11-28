"""ttbar: where does the unfolded uncertainty shrink? Per-bin nu2flow-style panel in the EveNet plotting style.

Calls EveNet's original renderer (downstreams/plotting/unfolding.py::plot_uncertainty_with_ratio) with the
paper colors and fonts. Data: per-bin sigmas saved in data/ttbar/unfolding_bins/source-table.csv
(best_checkpoint_step7300, native nu2flow RooUnfoldSvd, kreg=7, Hunfold(2)).
Upper: sigma_unf(model) / sigma_unf(MC-neutrino reconstruction); lower: 100 [1 - sigma(DGPO)/sigma(pretrained)].
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
from unittest.mock import patch

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from figures.common import figsize, repo_path, savefig, sha256, write_outputs
from styles.style import METHOD_COLORS, METHOD_PRETTY


def _renderer(path):
    spec = importlib.util.spec_from_file_location("evenet_unfolding_plot", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.plot_uncertainty_with_ratio


def make(cfg, style, out_root, formats):
    tab = pd.read_csv(repo_path(cfg["data"]))
    out = out_root / cfg["out"]
    plot = _renderer(cfg["evenet_renderer"])
    written, summary = [], []
    for obs in cfg["observables"]:
        t = tab[tab.observable == obs].sort_values("bin")
        assert len(t) == 16
        r_pre = (t.sigma_pretrained / t.sigma_mc_neutrino).to_numpy()
        r_dgpo = (t.sigma_dgpo / t.sigma_mc_neutrino).to_numpy()
        gain = 100 * (1 - t.sigma_dgpo.to_numpy() / t.sigma_pretrained.to_numpy())
        np.testing.assert_allclose(gain, t.reduction_vs_pretrained_percent, atol=1e-9)
        np.testing.assert_allclose(r_dgpo, t.ratio_dgpo_to_mcnu, rtol=1e-12)
        summary.append(dict(observable=obs, median_reduction_percent=float(np.median(gain)),
                            bins_improved=int((gain > 0).sum())))
        methods = [dict(name=METHOD_PRETTY["pretrained"], color=METHOD_COLORS["pretrained"], data=r_pre),
                   dict(name=cfg["dgpo_label"], color=METHOD_COLORS["dgpo_hybrid"], data=r_dgpo)]
        xlabel, bin_labels = cfg["xlabels"][obs]
        real = plt.subplots

        def sized(*a, **kw):
            kw["figsize"] = figsize(cfg["width_mm"], cfg["height_mm"])
            return real(*a, **kw)

        with style.context(), patch.object(plt, "subplots", sized), patch.object(plt, "show"), \
                contextlib.redirect_stdout(io.StringIO()):
            plot(cfg["mtt_labels"], bin_labels, xlabel, methods, METHOD_PRETTY["pretrained"], out,
                 save_name=None, ratio_baseline_min=min(-0.005, gain.min() / 100 - 0.005),
                 ratio_baseline_max=max(0.03, gain.max() / 100 + 0.008), ratio_y_label="Reduction vs\npretrained")
            fig = plt.gcf()
            ax_top, ax_bot = fig.axes[:2]
            for txt in ax_top.texts:
                txt.set_fontsize(style.base_font_size * 0.95)
            for ln in ax_top.lines + ax_bot.lines:
                if ln.get_color() == "black":
                    ln.set_linewidth(0.6)
                else:
                    ln.set_linewidth(style.line_width)
            for leg in fig.legends:
                for txt in leg.get_texts():
                    txt.set_fontsize(style.base_font_size)
                for h in leg.legend_handles:
                    h.set_linewidth(style.line_width)
            ax_top.set_ylabel(r"$\sigma_{\mathrm{unf}}/\sigma_{\mathrm{unf}}^{\mathrm{MC}\,\nu}$")
            ax_bot.yaxis.set_major_locator(mticker.MultipleLocator(0.02))
            ax_bot.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
            written += savefig(fig, out, f"{cfg['stem']}-{obs}", formats)
            plt.close(fig)
    caption = """
**Question.** Where does the unfolded uncertainty shrink after DGPO post-training?

**Caption.** Upper: unfolded uncertainty relative to the MC-neutrino reconstruction, both unfolded to the same parton
target; lower: reduction 100 [1 - sigma(DGPO)/sigma(pretrained)] per joint (m_tt, X) bin. Native nu2flow RooUnfoldSvd,
4x4 bins, kreg = 7, Hunfold(2); response and measured histogram from the same 38,385 events; response MC statistics
not included; no intervals. Renderer: EveNet downstreams/plotting/unfolding.py::plot_uncertainty_with_ratio with the
paper colours. Medians: """ + ", ".join(f"{r['observable']} {r['median_reduction_percent']:.2f}% ({r['bins_improved']}/16)" for r in summary)
    write_outputs(out, tables={"source-table.csv": tab[tab.observable.isin(cfg["observables"])], "summary.csv": pd.DataFrame(summary)},
                  caption=caption, provenance={"inputs": {cfg["data"]: sha256(repo_path(cfg["data"]))},
                                               "renderer": cfg["evenet_renderer"], "renderer_sha256": sha256(cfg["evenet_renderer"])})
    return written
