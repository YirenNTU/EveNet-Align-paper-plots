"""Draw Figure 4 and its independently placeable REVTeX components."""
import argparse
from pathlib import Path
from shutil import copyfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from config import BASE_STYLE
from figure4_config import CORRELATIONS, INJECTIONS, LAYOUT, MARKERS, OBSERVABLES, PRINT, RUNS, STYLE
from figures.common import figsize, repo_path, signed
from figures.ztautau_figure4_data import load
from styles.style import tau_label

STEM = "Figure4_ztautau"


def legend(frame):
    stroke = STYLE["swatch_outline"]
    handles = []
    for model in RUNS:
        color = STYLE["colors"][model]
        edge = np.array(to_rgb(color)) * stroke["brightness"]
        handles.append(Patch(facecolor=color, edgecolor=edge, linewidth=stroke["width_pt"]))
    frame.legend(handles, [STYLE["labels"][m] for m in RUNS], loc="center", ncols=len(RUNS),
                 fontsize=PRINT["legend_pt"], **STYLE["legend_style"])


def plot_area(frame, code):
    """Use physical points for the margins and gaps in each independently exported frame."""
    width, height = frame.get_position().size * frame.figure.get_size_inches() * 72
    frame.set(xlim=(0, width), ylim=(0, height))
    frame.text(1.5, height-2.7, f"({code})", weight="bold", fontsize=PRINT["letter_pt"], va="top")
    left, bottom, right, top = LAYOUT[code]["margin"]
    return left, bottom, width-left-right, height-bottom-top


def ticks(axis, major, minor):
    axis.set_major_locator(MultipleLocator(major))
    axis.set_minor_locator(MultipleLocator(minor))


def precision(frame, points):
    spec = LAYOUT["a"]
    ax = frame.inset_axes(plot_area(frame, "a"), transform=frame.transData)
    ax.set(xlim=spec["xlim"], ylim=spec["ylim"], xlabel=r"$W_1(\Delta\theta_A)$ [mrad]",
           ylabel=r"Concurrence uncertainty $\sigma_C$")
    ticks(ax.xaxis, *spec["xticks"])
    ticks(ax.yaxis, *spec["yticks"])
    base, final = points.loc["pretrained"], points.loc["hybrid"]
    ax.axvline(base.w1_mrad, **LAYOUT["guide"])
    ax.axhline(base.sigma_C, **LAYOUT["guide"])
    ax.annotate("", xy=(final.w1_mrad, final.sigma_C), xytext=(base.w1_mrad, base.sigma_C),
                arrowprops=dict(arrowstyle="-|>", lw=spec["arrow_lw"], color=spec["arrow_color"],
                                shrinkA=5, shrinkB=5, mutation_scale=9))
    for model, row in points.iterrows():
        assert spec["xlim"][0] < row.w1_mrad < spec["xlim"][1]
        assert spec["ylim"][0] < row.sigma_C < spec["ylim"][1]
        marker, size = MARKERS[model]
        ax.plot(row.w1_mrad, row.sigma_C, marker=marker, ms=size+1.2, ls="none", zorder=3,
                color=STYLE["colors"][model], mec="white", mew=0.5)
    ax.annotate(signed(-final.w1_reduction_pct, 1)+"%", ((base.w1_mrad+final.w1_mrad)/2, base.sigma_C),
                xytext=(0, 4), textcoords="offset points", ha="center", fontsize=spec["annotation_pt"])
    ax.annotate(signed(-final.sigma_C_reduction_pct, 1)+"%", (base.w1_mrad, (base.sigma_C+final.sigma_C)/2),
                xytext=(3, 0), textcoords="offset points", va="center", fontsize=spec["annotation_pt"])


def bias(frame, data):
    spec = LAYOUT["b"]
    x, y, w, h = plot_area(frame, "b")
    left = x
    width = (w-sum(spec["gaps"])) / len(OBSERVABLES)
    groups = np.arange(len(INJECTIONS))
    labels = [f"{p:+g}" if abs(p) == 1 else f"{p:g}" for p in INJECTIONS.values()]
    for j, obs in enumerate(OBSERVABLES):
        ax = frame.inset_axes([left, y, width, h], transform=frame.transData)
        limits, major, minor = spec["axes"][obs[0]]
        ax.set(ylim=limits, xlim=(-0.5, groups[-1]+0.5))
        ax.set_title(tau_label(obs), fontsize=STYLE["typography"]["axes.labelsize"], pad=4)
        ax.set_xticks(groups, [s.replace("-", "−") for s in labels])
        ax.tick_params(axis="x", length=0)
        ticks(ax.yaxis, major, minor)
        if j == 0:
            ax.set_ylabel(r"$O_{\rm fit}-O_{\rm MC}$")
        elif obs[0] == OBSERVABLES[j-1][0]:
            ax.tick_params(labelleft=False)
        ax.axhline(0, **LAYOUT["guide"])
        for i, model in enumerate(RUNS):
            selected = data[(data.observable == obs) & (data.model == model)]
            rows = selected.set_index("sample").loc[list(INJECTIONS)]
            assert (rows.residual-rows.err_down > limits[0]).all()
            assert (rows.residual+rows.err_up < limits[1]).all()
            marker, size = MARKERS[model]
            shift = (2*i-1)*spec["displacement"]
            ax.errorbar(groups+shift, rows.residual, yerr=rows[["err_down", "err_up"]].to_numpy().T,
                        fmt=marker, ls="none", ms=size*spec["marker_scale"], color=STYLE["colors"][model],
                        elinewidth=spec["error_lw"], capsize=spec["capsize"], mew=0.8)
        if j < len(spec["gaps"]):
            left += width + spec["gaps"][j]
    frame.text(x+w/2, 9, r"Injected polarization $P$", ha="center", va="bottom",
               fontsize=STYLE["typography"]["axes.labelsize"])


def correlations(frame, history):
    spec = LAYOUT["c"]
    x, y, w, h = plot_area(frame, "c")
    n = int(np.sqrt(len(CORRELATIONS)))
    assert n*n == len(CORRELATIONS)
    dx, dy = spec["column_gap"], spec["row_gap"]
    width, height = (w-(n-1)*dx)/n, (h-(n-1)*dy)/n
    color = STYLE["colors"]["hybrid"]
    steps = history.index.to_numpy()/1000
    assert spec["xlim"][0] <= steps.min() and steps.max() < spec["xlim"][1]
    assert spec["ylim"][0] < history.min().min() and history.max().max() < spec["ylim"][1]
    for i, name in enumerate(CORRELATIONS):
        row, col = divmod(i, n)
        rect = [x+col*(width+dx), y+(n-1-row)*(height+dy), width, height]
        ax = frame.inset_axes(rect, transform=frame.transData)
        ax.set(xlim=spec["xlim"], ylim=spec["ylim"])
        ticks(ax.xaxis, *spec["xticks"])
        ticks(ax.yaxis, *spec["yticks"])
        ax.tick_params(labelleft=col == 0, labelbottom=row == n-1)
        ax.set_title(tau_label(name), fontsize=STYLE["typography"]["axes.labelsize"], pad=3.5)
        ax.axhline(0, **LAYOUT["guide"])
        gain = history[name].to_numpy()
        ax.plot(steps, gain, color=color, lw=PRINT["line_lw"], marker="o", ms=spec["end_ms"],
                mew=0, markevery=[-1])
        ax.text(0.047, 0.91, signed(gain[-1], 1)+"%", transform=ax.transAxes, va="top",
                fontsize=spec["annotation_pt"])
    size = STYLE["typography"]["axes.labelsize"]
    frame.text(x+w/2, 3, r"Policy updates [$10^3$]", ha="center", va="bottom", fontsize=size)
    frame.text(x-26, y+h/2, "Uncertainty reduction [%]", rotation=90, ha="center", va="center", fontsize=size)


def render(out, points, fits, history):
    fig = plt.figure(figsize=figsize(LAYOUT["width_mm"], sum(LAYOUT["row_mm"])))
    gs = GridSpec(3, 2, figure=fig, left=0, right=1, top=1, bottom=0, hspace=0,
                  height_ratios=LAYOUT["row_mm"], width_ratios=LAYOUT["top_widths"],
                  wspace=LAYOUT["top_gap"])
    frames = {k: fig.add_subplot(s) for k, s in
              (("legend", gs[0, :]), ("a", gs[1, 0]), ("b", gs[1, 1]), ("c", gs[2, :]))}
    for frame in frames.values():
        frame.set_axis_off()
    legend(frames["legend"])
    precision(frames["a"], points)
    bias(frames["b"], fits)
    correlations(frames["c"], history)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{STEM}.{ext}")
    for key, frame in frames.items():
        for other in frames.values():
            other.set_visible(other is frame)
        bounds = frame.get_position().transformed(fig.transFigure).transformed(fig.dpi_scale_trans.inverted())
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{STEM}_{key}.{ext}", bbox_inches=bounds)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=repo_path("output/figure4"))
    out = parser.parse_args().output
    out.mkdir(exist_ok=True, parents=True)
    points, fits, history = load()
    points.to_csv(out / "concurrence.csv")
    fits.to_csv(out / "injections.csv", index=False)
    history.to_csv(out / "spin-reductions.csv")
    for source in repo_path("manuscript/figure4").glob("*.tex"):
        if source.parent != out.resolve():
            copyfile(source, out / source.name)
    with BASE_STYLE.context(), plt.rc_context(STYLE["typography"]):
        render(out, points, fits, history)


if __name__ == "__main__":
    main()
