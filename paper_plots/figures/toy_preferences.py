"""Toy inference from conditional reconstruction through precision and calibration."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from figures.common import figsize, repo_path, savefig, sha256, write_outputs
from figures.toy_conditional_width import load as load_offsets
from figures.toy_coverage import NOMINAL
from figures.toy_statistics import diagnostics
from styles.result_plot import minus


def grid(fig, bounds, rows, cols):
    x, y, w, h = bounds
    return fig.add_gridspec(rows, cols, left=x, bottom=y, right=x+w, top=y+h, hspace=0, wspace=0)


def legend(fig, bounds, handles, labels):
    x, y, w, h = bounds
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(x + w/2, y + h),
               ncols=len(handles), borderaxespad=0, handlelength=1.65, handletextpad=0.45, columnspacing=1.4)


def distributions(fig, cfg, layout, table, edges):
    gap = cfg["gap"]
    assert np.allclose(edges[[0, -1]], [-gap, gap])
    joined = np.r_[edges - gap, edges[1:] + gap]
    ticks = np.array([-2, 0, 2])
    mode = layout["distribution"]
    arms = cfg["arms"]
    groups = {"overlay": [arms], "grid": [[a] for a in arms],
              "rows": [[]] + [[a] for a in arms]}[mode]
    cols = 2 if mode == "grid" else 1
    assert len(groups) % cols == 0
    rows = len(groups) // cols
    cells = grid(fig, layout["a"], rows, cols)
    for i, models in enumerate(groups):
        ax = fig.add_subplot(cells[i])
        ax.axvline(0, ymax=0.71 if mode == "grid" else 1, color="0.55", ls=":", lw=0.6)
        for arm in [*models, "target"]:
            density = table.loc[table.arm == arm, "density"].to_numpy()  # less, then more
            if arm == "target" and mode != "overlay":
                ax.stairs(density, joined, fill=True, color="0.93", zorder=0)
            ax.stairs(density, joined, baseline=None, color=cfg["colors"][arm],
                      ls=cfg["linestyles"][arm], lw=0.8 if arm == "target" else 1.05)
        ax.set_xticks(np.r_[ticks - gap, ticks + gap], [minus(x) for x in np.tile(ticks, 2)])
        ax.set(xlim=(joined[0], joined[-1]), ylim=(0, 1.14 * table.density.max()))
        ax.xaxis.set_minor_locator(MultipleLocator(0.5))
        top, bottom = i < cols, i >= len(groups) - cols
        ax.tick_params(axis="x", which="both", labelbottom=bottom, bottom=bottom, top=top)
        ax.tick_params(axis="y", labelleft=i % cols == 0)
        if mode == "grid":
            ax.text(0.04, 0.85, cfg["labels"][models[0]], transform=ax.transAxes, va="center", fontsize=7.1)
        if mode == "rows":
            ax.set_yticks([0, 0.2, 0.4] if bottom else [0.2, 0.4])
            ax.tick_params(axis="y", labelsize=6.8)
            fig.text(layout["c"][0] - 5 / (72 * fig.get_figwidth()), ax.get_position().y0 + ax.get_position().height/2,
                     cfg["labels"][cfg["coverage"]["rows"][i]], ha="right", va="center")
            if not top:
                ax.spines["top"].set_visible(False)
            if not bottom:
                ax.spines["bottom"].set(color="0.65", linewidth=0.45)
        else:
            ax.yaxis.set_major_locator(MultipleLocator(0.2 if mode == "grid" else 0.1))
            ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    x, y, w, h = layout["a"]
    fig.text(x+w/2, y-22/(72*fig.get_figheight()), cfg["xlabel"], ha="center", fontsize=8.5)
    if mode != "rows":
        fig.text(0.009, y+h/2, "Density", rotation=90, va="center", fontsize=8.5)
    keys = ["target", *arms] if mode == "overlay" else ["target"]
    lines = [Line2D([], [], color=cfg["colors"][k], ls=cfg["linestyles"][k], lw=1.1) for k in keys]
    if mode == "rows":
        fig.text(x, y+h+0.012, "Density", fontsize=8)
    legend(fig, layout["a"], lines, [cfg["labels"][k] for k in keys])


def model_rows(ax, cfg, labels=True):
    arms = cfg["coverage"]["rows"]
    ax.set_yticks(range(len(arms)), [cfg["labels"][a] for a in arms])
    ax.set_ylim(len(arms)-0.5, -0.5)
    ax.tick_params(axis="y", length=0, pad=5, labelleft=labels)
    for y in np.arange(0.5, len(arms) - 1):
        ax.axhline(y, lw=0.4, color="0.72", zorder=1)


def precision(fig, cfg, layout, tab):
    x, y, w, h = layout["b"]
    col = layout.get("column_pt", 0) / (72 * fig.get_figwidth())
    ax = fig.add_axes((x, y, w - 2*col, h))
    model_rows(ax, cfg, layout["distribution"] != "rows")
    xi = cfg["nominal_xi"]
    nominal = tab[tab.xi_true == xi].set_index("arm")
    ax.set(xlim=cfg["precision_limits"], xlabel=rf"$\sigma_\xi$ [$10^{{-3}}$] at $\xi_\mathrm{{true}}={xi}$")
    ax.xaxis.set_major_locator(MultipleLocator(2 if w - 2*col > 0.30 else 4))
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    for i, arm in enumerate(cfg["coverage"]["rows"]):
        r, color = nominal.loc[arm], cfg["colors"][arm]
        lo, hi = cfg["precision_limits"]
        assert lo < 1e3 * r.sigma_asimov < hi
        assert lo < 1e3 * (r.sigma_empirical - r.sigma_empirical_se)
        assert 1e3 * (r.sigma_empirical + r.sigma_empirical_se) < hi
        ax.plot(1e3 * r.sigma_asimov, i-0.14, "o", ms=4.6, color=color, mfc="white", mew=1)
        ax.errorbar(1e3 * r.sigma_empirical, i+0.14, xerr=1e3 * r.sigma_empirical_se,
                    fmt="s", ms=3.8, color=color, capsize=1.7, capthick=0.75, lw=0.8)
    handles = [Line2D([], [], color="black", marker="o", mfc="white", ls="", ms=4.6),
               Line2D([], [], color="black", marker="s", ms=3.8, lw=0.8)]
    if col:
        ax.spines["right"].set_visible(False)
        for j, (metric, name) in enumerate([("sigma_asimov", "Asimov"), ("sigma_empirical", "Empirical")]):
            v = fig.add_axes((x + w - (2-j)*col, y, col, h))
            model_rows(v, cfg, labels=False)
            v.set_xticks([])
            v.spines["left"].set(color="0.55", linewidth=0.5)
            v.spines["right"].set_visible(j == 1)
            v.legend([handles[j]], [name], loc="lower center", bbox_to_anchor=(0.5, 1),
                     handlelength=1.1, handletextpad=0.4, borderaxespad=0, fontsize=7.2)
            for i, arm in enumerate(cfg["coverage"]["rows"]):
                v.text(0.5, i, f"{1e3 * nominal.loc[arm, metric]:.1f}", ha="center", va="center")
    else:
        legend(fig, layout["b"], handles, ["Asimov", "Pseudo-experiments"])


def calibration(fig, cfg, layout, tab):
    specs = cfg["diagnostics"]
    cells = grid(fig, layout["c"], 1, len(specs))
    ref = {"bias": 0, "pull_mean": 0, "pull_width": 1, "coverage": NOMINAL}
    coverage = cfg["coverage"]
    offsets = dict(zip(coverage["xis"], np.linspace(-0.26, 0.26, len(coverage["xis"]))))
    assert tab.n_pe.nunique() == 1
    for i, (metric, label, scale, limits, step) in enumerate(specs):
        ax = fig.add_subplot(cells[i])
        model_rows(ax, cfg, labels=i == 0)
        if i:
            ax.spines["left"].set(linewidth=0.5, color="0.5")
        if i != len(specs)-1:
            ax.spines["right"].set_visible(False)
        if metric == "coverage":
            ax.axvspan(scale * tab.coverage_low.iloc[0], scale * tab.coverage_high.iloc[0],
                       color="0.9", lw=0, zorder=0)
        ax.axvline(ref[metric] * scale, lw=0.65, color="0.25", ls="--", zorder=1)
        ax.set(xlim=limits, xlabel=label)
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.xaxis.set_minor_locator(MultipleLocator(step/4))
        for row in tab.itertuples():
            x, dx = scale * getattr(row, metric), scale * getattr(row, metric + "_se")
            assert limits[0] < x-dx and x+dx < limits[1], (row.model, row.xi_true, metric)
            y = coverage["rows"].index(row.arm) + offsets[row.xi_true]
            color = cfg["colors"][row.arm]
            ax.errorbar(x, y, xerr=dx, fmt=cfg["injection_markers"][row.xi_true],
                        mfc="white" if row.xi_true == cfg["nominal_xi"] else color,
                        ms=3.6, mew=0.8, color=color, lw=0.75, capsize=1.4)
    handles = [Line2D([], [], color="0.2", marker=cfg["injection_markers"][x], ls="", ms=3.8,
                      mfc="white" if x == cfg["nominal_xi"] else "0.2") for x in offsets]
    handles.extend([Line2D([], [], color="0.25", ls="--", lw=0.65), Patch(fc="0.9")])
    labels = [rf"$\xi_\mathrm{{true}}={x}$" for x in offsets] + ["Nominal", r"Coverage band ($\pm 2$ SE)"]
    legend(fig, layout["c"], handles, labels)


def make(cfg, style, out_root, formats):
    assert cfg["coverage"]["rows"] == ["target", *cfg["arms"]]
    table, edges, n = load_offsets(cfg)
    # Verify the event projection against the independently stored histograms at the paper binning.
    frozen, bins, n_frozen = load_offsets(dict(cfg, events=None))
    if np.array_equal(edges, bins):
        assert n == n_frozen and table.equals(frozen)
    tab, paths = diagnostics(cfg)
    out = out_root / cfg["out"]
    written = []
    with style.context(), plt.rc_context(cfg["typography"]):
        for name, layout in cfg["layouts"].items():
            fig = plt.figure(figsize=figsize(*layout["size_mm"]))
            for letter, x in zip("abc", layout["letter_x"]):
                _, bottom, _, height = layout[letter]
                y = bottom + height + 8/(72*fig.get_figheight())
                fig.text(x, y, f"({letter})", ha="left", va="center", fontsize=9)
            distributions(fig, cfg, layout, table, edges)
            precision(fig, cfg, layout, tab)
            calibration(fig, cfg, layout, tab)
            stem = cfg["stem"] if name == cfg["primary"] else f"{cfg['stem']}-layout-{name.lower()}"
            written.extend(savefig(fig, out, stem, formats))
            plt.close(fig)
    paths.extend(repo_path(cfg[k]) for k in ("events", "data", "metrics", "evaluation", "wasserstein", "summary"))
    caption = repo_path("figures/toy_preferences.tex").read_text()
    write_outputs(out, tables={"source-table.csv": tab, "conditional-bins.csv": table},
                  caption=f"~~~latex\n{caption}~~~",
                  provenance={"inputs": {p.name: sha256(p) for p in paths}, "n_events": n,
                              "policy_step": cfg["step"], "bootstrap": cfg["bootstrap"],
                              "primary_layout": cfg["primary"], "gap_in_w": cfg["gap"]})
    return written
