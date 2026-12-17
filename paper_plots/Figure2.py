"""Export Figure 2 as individual Matplotlib panels and optional print composites."""
import argparse
import json
import subprocess
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from config import BASE_STYLE
from figure2_config import FIGURE2, PRINT
from figures.common import figsize, repo_path, savefig, sha256
from figures.toy_conditional_width import load
from figures.toy_coverage import NOMINAL
from figures.toy_preferences import calibration
from figures.toy_statistics import diagnostics
from styles import result_plot as rp


def export(fig, out, name):
    savefig(fig, out, "Figure2_" + name, ("pdf", "png"))


def model_key(fig, cfg, center, fontsize, outlined=False):
    """Center the two baselines separately from the three reward choices."""
    x, y = center
    gap = 0.24 * fontsize / (72 * fig.get_figheight())
    order = cfg["coverage"]["rows"]
    for arms, loc, dy in [(order[:2], "lower center", gap), (order[2:], "upper center", -gap)]:
        handles = []
        for arm in arms:
            face = cfg["colors"][arm]
            stroke = cfg["swatch_outline"]
            edge = tuple(c * stroke["brightness"] for c in to_rgb(face)) if outlined else "none"
            handles.append(Patch(facecolor=face, edgecolor=edge, linewidth=stroke["width_pt"]))
        fig.legend(handles, [cfg["labels"][arm] for arm in arms], ncols=len(arms),
                   frameon=False, loc=loc, bbox_to_anchor=(x, y + dy),
                   fontsize=fontsize, **cfg["legend_style"])


def conditional_data(cfg, out):
    """Validate event binning while retaining the original conditional coordinates."""
    tab, edges, n = load(cfg)
    frozen, frozen_edges, n_frozen = load(dict(cfg, events=None))
    pd.testing.assert_frame_equal(tab, frozen)
    np.testing.assert_allclose(edges, frozen_edges)
    gap = cfg["gap"]
    assert n == n_frozen and edges[0] == -gap and edges[-1] == gap
    shift = np.where(tab.side == "less", -gap, gap)
    tab = tab.assign(position_low=tab.low + shift, position_high=tab.high + shift,
                     n_events=n, method=tab.arm.map(cfg["labels"]))
    tab.to_csv(out / "Figure2_conditional_bins.csv", index=False)
    joined = np.r_[edges - gap, edges[1:] + gap]
    return tab, joined


def draw_conditional(ax, cfg, tab, joined):
    gap = cfg["gap"]
    for arm in cfg["coverage"]["rows"]:
        density = tab.loc[tab.arm == arm, "density"].to_numpy()
        if arm == "target":
            ax.stairs(density, joined, fill=True, facecolor=cfg["colors"][arm], edgecolor="none", lw=0)
        else:
            ax.stairs(density, joined, baseline=None, color=cfg["colors"][arm],
                      ls=cfg["linestyles"][arm], lw=cfg["line_lw"])
    ticks = np.array([-2, 0, 2])
    ax.set_xticks(np.r_[ticks-gap, ticks+gap], [rp.minus(v) for v in np.tile(ticks, 2)])
    ax.xaxis.set_minor_locator(MultipleLocator(0.5))
    ax.set(xlim=joined[[0, -1]], ylim=(0, 1.08 * tab.density.max()),
           xlabel=cfg["xlabel"], ylabel="Density")


def conditional(cfg, out, tab, joined):
    with rp.context():
        fig, ax = plt.subplots(figsize=cfg["fig_in"])
        draw_conditional(ax, cfg, tab, joined)
        rp.style_axis(ax)
        export(fig, out, "a_no_legend")
        model_key(fig, cfg, center=(ax.get_position().x0 + ax.get_position().width / 2, 0.986), fontsize=17)
        export(fig, out, "a")
        plt.close(fig)


def separate_key(cfg, out, fontsize=8.5, outlined=False, formats=("pdf", "png")):
    fig = plt.figure(figsize=figsize(*cfg["sizes_mm"]["legend"]))
    model_key(fig, cfg, center=(0.5, 0.5), fontsize=fontsize, outlined=outlined)
    with plt.rc_context({"savefig.bbox": "tight", "savefig.pad_inches": 0.025}):
        savefig(fig, out, "Figure2_legend_outlined" if outlined else "Figure2_legend", formats)
    plt.close(fig)


def measurements(cfg, out):
    """Join full-precision Asimov results and distances to the validated toy summaries."""
    tab, paths = diagnostics(cfg)
    distances = json.loads(repo_path(cfg["wasserstein"]).read_text())["w1"]
    keys = cfg["coverage"]["coverage_key"]
    nominal = tab.xi_true == cfg["nominal_xi"]
    w1 = {}
    samples = []
    for arm, path in zip(cfg["coverage"]["rows"], paths):
        key = keys[arm]
        run = key if arm in ("target", "pretrained") else f"{key}:{cfg['step']}"
        w1[arm] = distances[run]
        saved = json.loads(path.read_text())["models"][key]
        for row in tab.loc[tab.arm == arm].itertuples():
            record = saved[str(row.xi_true)]
            values = pd.DataFrame({k: record[k] for k in ("xi_hat", "sigma_stat", "sigma_resp")})
            total = np.hypot(values.sigma_stat, values.sigma_resp)
            z = (values.xi_hat - row.xi_true) / total
            within = z.abs() <= 1
            np.testing.assert_allclose(
                [z.mean(), z.std(ddof=1), within.mean()],
                [row.pull_mean, row.pull_width, record["cov_tot_true"]],
                rtol=0, atol=1e-12)
            assert within.sum() == row.hits
            samples.append(values.assign(arm=arm, model=key, xi_true=row.xi_true,
                                         trial=values.index, sigma_total=total, pull=z, covered=within))
    tab.loc[nominal, "w1"] = tab.loc[nominal, "arm"].map(w1)
    tab.loc[nominal, "w1_kind"] = np.where(tab.loc[nominal, "arm"] == "target",
                                          "two-sample floor", "model vs target")
    tab["w1_milli"] = 1e3 * tab.w1
    tab["sigma_asimov_milli"] = 1e3 * tab.sigma_asimov
    tab["coverage_nominal"] = NOMINAL
    tab.to_csv(out / "Figure2_statistics.csv", index=False)
    trials = pd.concat(samples, ignore_index=True)
    trials.to_csv(out / "Figure2_pulls.csv", index=False)
    paths.extend(repo_path(cfg[k]) for k in ("events", "data", "evaluation", "metrics", "wasserstein", "summary"))
    provenance = {"inputs": {p.name: sha256(p) for p in paths}, "step": cfg["step"],
                  "bootstrap": cfg["bootstrap"], "nominal_xi": cfg["nominal_xi"]}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return tab, tab[nominal].set_index("arm"), trials[trials.xi_true == cfg["nominal_xi"]]


def draw_precision(ax, cfg, nominal):
    settings = cfg["scatter"]
    ax.set(xlim=settings["xlim"], ylim=settings["ylim"],
           xlabel=r"$W_1$ for $\cos\omega$ [$10^{-3}$]",
           ylabel=r"Asimov $\sigma_\xi$ [$10^{-3}$]")
    for axis, major, minor in [(ax.xaxis, 10, 2), (ax.yaxis, 2, 0.5)]:
        axis.set_major_locator(MultipleLocator(major))
        axis.set_minor_locator(MultipleLocator(minor))
    baseline = nominal.loc["pretrained"]
    guide = dict(color="0.65", ls=(0, (4, 3)), lw=0.65, zorder=0)
    ax.axvline(baseline.w1_milli, **guide)
    ax.axhline(baseline.sigma_asimov_milli, **guide)
    points = {}
    for arm, row in nominal.iterrows():
        marker, ms = cfg["markers"][arm]
        color = cfg["colors"][arm]
        x, y = points[arm] = (row.w1_milli, row.sigma_asimov_milli)
        assert settings["xlim"][0] < x < settings["xlim"][1]
        assert settings["ylim"][0] < y < settings["ylim"][1]
        ax.plot(x, y, marker=marker, ms=ms, ls="none", mew=0 if arm == "target" else 0.6,
                mec=color, mfc=color)
    return points


def label_points(ax, cfg, points):
    settings = cfg["scatter"]
    for arm, (x, y) in points.items():
        dx, dy, ha, va = settings["offsets"][arm]
        ax.annotate(cfg["labels"][arm].replace(" (", "\n("), (x, y),
                    xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=7.5,
                    multialignment="center", linespacing=1.12)


def precision(cfg, out, nominal):
    fig = plt.figure(figsize=figsize(*cfg["sizes_mm"]["scatter"]))
    ax = fig.add_axes(cfg["scatter"]["bounds"])
    points = draw_precision(ax, cfg, nominal)
    export(fig, out, "b_no_labels")
    label_points(ax, cfg, points)
    export(fig, out, "b")
    plt.close(fig)


def pull_histograms(cfg, out, trials):
    opts = cfg["pulls"]
    edges = np.linspace(*opts["range"], opts["n_bins"] + 1)
    assert -1 in edges and 1 in edges
    bins = []
    for arm in cfg["coverage"]["rows"]:
        z = trials.loc[trials.arm == arm, "pull"].to_numpy()
        counts = np.histogram(z, edges)[0]
        density = counts / (len(z) * np.diff(edges))
        assert density.max() < opts["ymax"]
        bins.append(pd.DataFrame(dict(arm=arm, method=cfg["labels"][arm], n_pe=len(z),
                                      low=edges[:-1], high=edges[1:], count=counts, density=density,
                                      underflow=(z < edges[0]).sum(), overflow=(z > edges[-1]).sum())))
    hist = pd.concat(bins, ignore_index=True)
    hist.to_csv(out / "Figure2_pull_bins.csv", index=False)
    return hist, edges


def draw_pulls(cfg, nominal, hist, edges, orientation):
    """One empirical density per model. Only the reference curve is analytical."""
    opts = cfg["pulls"]
    across = orientation == "horizontal"
    models = cfg["coverage"]["rows"]
    count = len(models)
    rows, cols = (1, count) if across else (count, 1)
    x, y, w, h = opts["bounds"][orientation]
    fig, axes = plt.subplots(rows, cols, sharex=True, sharey=True,
                             figsize=figsize(*cfg["sizes_mm"][orientation]))
    fig.subplots_adjust(left=x, bottom=y, right=x+w, top=y+h, wspace=0, hspace=0.36)
    grid = np.linspace(edges[0], edges[-1], 501)
    normal = np.exp(-0.5 * grid**2) / np.sqrt(2 * np.pi)
    for i, (ax, arm) in enumerate(zip(axes, models)):
        col = cfg["colors"][arm]
        d = hist.loc[hist.arm == arm, "density"].to_numpy()
        ax.axvspan(-1, 1, lw=0, color=opts["shade"], zorder=0)
        ax.stairs(d, edges, fill=True, facecolor=col, edgecolor="none", lw=0,
                  alpha=1 if arm == "target" else opts["fill_alpha"])
        for limit in [-1, 1]:
            ax.axvline(limit, color="0.48", lw=0.6, ls=(0, (2.6, 2.2)))
        outline = opts.get("target_outline") if arm == "target" else col
        if outline:
            ax.stairs(d, edges, color=outline, baseline=None, lw=0.95)
        ax.plot(grid, normal, **opts["normal"])
        ax.set(xlim=opts["range"], ylim=(0, opts["ymax"]))
        ax.set_yticks([0, 0.2, 0.4], ["0", "0.2", "0.4"])
        ax.yaxis.set_minor_locator(MultipleLocator(0.1))
        ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.set_xticks([-2, 0, 2] if across else np.arange(-4, 5, 2))
        label = cfg["labels"][arm]
        coverage = f"{nominal.loc[arm, 'coverage']:.1%}"
        if across:
            ax.set_title(label.replace(" (", "\n("), pad=4, fontsize=7.3)
            ax.text(0.94, 0.89, opts.get("coverage_prefix", "") + coverage,
                    transform=ax.transAxes, ha="right", va="top", multialignment="center",
                    fontsize=7.3, linespacing=1.10)
            if i:
                ax.spines["left"].set(color="0.55", linewidth=0.5)
                ax.tick_params(axis="y", which="both", left=False)
            if i < count - 1:
                ax.spines["right"].set_visible(False)
                ax.tick_params(axis="y", which="both", right=False)
        else:
            ax.set_title(label, loc="left", pad=3.2, fontsize=7.7)
            ax.set_title("Coverage " + coverage, loc="right", pad=3.2, fontsize=7.5)
            ax.tick_params(axis="x", labelbottom=i == count - 1)
    return fig


def pulls(cfg, out, nominal, hist, edges, orientation):
    fig = draw_pulls(cfg, nominal, hist, edges, orientation)
    across = orientation == "horizontal"
    x, y, w, h = cfg["pulls"]["bounds"][orientation]
    fig.text(x+w/2, 0.037 if across else 0.014,
             r"Pull $(\hat{\xi}-\xi_{\mathrm{true}})/\sigma_{\mathrm{tot}}$",
             ha="center", va="bottom", fontsize=8.5)
    fig.text(0.009 if across else 0.013, y+h/2, "Density", va="center", rotation=90, fontsize=8.5)
    export(fig, out, "c_horizontal" if across else "c")
    plt.close(fig)


def print_panels(cfg, out, table, joined, nominal, hist, edges, layout=PRINT):
    """Draw at final size. The two top panels have identical media boxes and axes."""
    out.mkdir(exist_ok=True, parents=True)
    width, height = layout["column_mm"], layout["top_mm"]
    full, bottom = layout["text_mm"], layout["bottom_mm"]
    assert full > 2 * width, "Two full-size panels must fit with a gap."

    def frame(w, h, top):
        left, right, base = layout["left_mm"], layout["right_mm"], layout["bottom_margin_mm"]
        return left/w, base/h, 1-(left+right)/w, 1-(top+base)/h

    def finish(fig, letter, bounds, xlabel, ylabel):
        x, y, w, h = bounds
        wp, hp = 72 * fig.get_size_inches()
        fig.text(1.5/wp, 1-1.5/hp, f"({letter})", ha="left", va="top",
                 weight="bold", fontsize=layout["letter_pt"])
        fig.text(x+w/2, 3/hp, xlabel, ha="center", va="bottom", fontsize=cfg["typography"]["axes.labelsize"])
        fig.text(7/wp, y+h/2, ylabel, ha="center", va="center", rotation=90,
                 fontsize=cfg["typography"]["axes.labelsize"])
        savefig(fig, out, "Figure2_" + letter, ("pdf",))
        plt.close(fig)

    bounds = frame(width, height, layout["top_margin_mm"])
    for letter in ("a", "b"):
        fig = plt.figure(figsize=figsize(width, height))
        ax = fig.add_axes(bounds)
        if letter == "a":
            draw_conditional(ax, dict(cfg, line_lw=layout["line_lw"]), table, joined)
            # The local tick sequence restarts on the other side of this boundary.
            if layout["solution_divider"]:
                ax.axvline(0, zorder=0, **layout["solution_divider"])
            ax.yaxis.set_major_locator(MultipleLocator(0.1))
            ax.yaxis.set_minor_locator(MultipleLocator(0.025))
        else:
            settings = dict(cfg["scatter"], ylim=layout["scatter_ylim"])
            points = draw_precision(ax, dict(cfg, scatter=settings), nominal)
            label_points(ax, cfg, points)
        xlabel, ylabel = ax.get_xlabel(), ax.get_ylabel()
        ax.set(xlabel="", ylabel="")
        finish(fig, letter, bounds, xlabel, ylabel)

    row = frame(full, bottom, layout["pull_header_mm"])
    opts = dict(cfg, sizes_mm={"horizontal": (full, bottom)},
                pulls=dict(cfg["pulls"], bounds={"horizontal": row}, **layout["pull_style"]))
    fig = draw_pulls(opts, nominal, hist, edges, "horizontal")
    finish(fig, "c", row, r"Pull $(\hat{\xi}-\xi_{\mathrm{true}})/\sigma_{\mathrm{tot}}$", "Density")

    for outlined in (False, True):
        separate_key(cfg, out, fontsize=layout["legend_pt"], outlined=outlined, formats=("pdf",))


def make(cfg, out):
    out.mkdir(exist_ok=True, parents=True)
    assert cfg["coverage"]["rows"] == ["target", *cfg["arms"]]
    table, joined = conditional_data(cfg, out)
    conditional(cfg, out, table, joined)
    tab, nominal, trials = measurements(cfg, out)
    hist, edges = pull_histograms(cfg, out, trials)
    with BASE_STYLE.context(), plt.rc_context(cfg["typography"]):
        print_panels(cfg, out / "print", table, joined, nominal, hist, edges)
        separate_key(cfg, out)
        precision(cfg, out, nominal)
        for orientation in cfg["pulls"]["bounds"]:
            pulls(cfg, out, nominal, hist, edges, orientation)
        fig = plt.figure(figsize=figsize(*cfg["sizes_mm"]["appendix"]))
        ink = {**cfg["colors"], "target": cfg["whisker_gray"]}
        calibration(fig, dict(cfg, colors=ink), {"c": cfg["appendix_bounds"]}, tab)
        export(fig, out, "appendix")
        plt.close(fig)
    templates = repo_path("manuscript/figure2")
    if templates != out.resolve():
        for path in templates.rglob("*.tex"):
            copyfile(path, out / path.relative_to(templates))
    print(nominal[["w1_milli", "sigma_asimov_milli", "pull_mean", "pull_width", "hits", "coverage"]]
          .to_string())


def assemble(directory):
    """Use the same four PDF objects as the editable LaTeX layout."""
    variants = {
        "Figure2": r"\def\WithoutLegend{}",
        "Figure2_with_legend": "",
        "Figure2_outlined": r"\def\FigTwoLegend{legend_outlined}",
    }
    with TemporaryDirectory() as tmp:
        for name, options in variants.items():
            command = ["pdflatex", "-halt-on-error", "-interaction=nonstopmode",
                       f"-output-directory={tmp}", f"-jobname={name}",
                       options + r"\input{Figure2_with_legend.tex}"]
            result = subprocess.run(command, cwd=directory, stdout=subprocess.PIPE, text=True)
            if result.returncode:
                raise RuntimeError(f"Could not assemble {name}:\n{result.stdout}")
            copyfile(Path(tmp) / f"{name}.pdf", directory / f"{name}.pdf")
    for stem, preview in (("Figure2_with_legend", "Figure2_preview"),
                          ("Figure2_outlined", "Figure2_preview_outlined")):
        subprocess.run(["pdftoppm", "-singlefile", "-scale-to", "1380", "-png",
                        f"{stem}.pdf", preview], cwd=directory, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=repo_path("output/figure2"))
    parser.add_argument("--assemble", action="store_true",
                        help="Also build the print PDFs and previews with pdfLaTeX and pdftoppm.")
    args = parser.parse_args()
    make(FIGURE2, args.output)
    if args.assemble:
        assemble(args.output / "print")
