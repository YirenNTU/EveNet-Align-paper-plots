"""Compose the ttbar measurements from the native evaluation files and Table V."""
import argparse
from pathlib import Path
from shutil import copyfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import LogLocator, MultipleLocator, NullFormatter

from config import BASE_STYLE
from figure3_config import BINS, LAYOUT, OBS, RUNS, STYLE, X_METRIC
from figures.common import figsize, repo_path
from figures.ttbar_figure3_data import load

STEM = "Figure3_ttbar"


def legend(ax):
    models = ["pretrained", *(v[1] for v in RUNS.values())]
    handles = []
    stroke = STYLE["swatch_outline"]
    for model in models:
        color = STYLE["colors"][model]
        edge = np.array(to_rgb(color)) * stroke["brightness"]
        handles.append(Patch(facecolor=color, edgecolor=edge, linewidth=stroke["width_pt"]))
    ax.legend(handles, [STYLE["labels"][m] for m in models], loc="center", ncols=len(handles),
              fontsize=LAYOUT["key_pt"], **STYLE["legend_style"])


def plot_bounds(frame, code):
    width, height = frame.get_position().size * frame.figure.get_size_inches() * 72
    left, bottom, right, top = LAYOUT["plot_margin_pt"][code]
    return left/width, bottom/height, 1-(left+right)/width, 1-(bottom+top)/height


def letter(frame, code):
    frame.annotate(f"({code})", (0, 1), xycoords="axes fraction", xytext=(1.5, -2.7),
                   textcoords="offset points", ha="left", va="top", weight="bold",
                   fontsize=LAYOUT["letter_pt"])


def trajectory(frame, points):
    ax = frame.inset_axes(plot_bounds(frame, "a"))
    col = X_METRIC["column"]
    ax.set(xscale="log", xlim=X_METRIC["limits"], ylim=LAYOUT["trajectory_ylim"],
           xlabel=X_METRIC["label"], ylabel="Median uncertainty reduction [%]")
    ax.set_xticks(X_METRIC["ticks"], [f"{x:g}" for x in X_METRIC["ticks"]])
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_minor_locator(MultipleLocator(0.25))
    guide = dict(color="0.65", ls=(0, (4, 3)), lw=0.65, zorder=0)
    ax.axvline(1, **guide)
    ax.axhline(0, **guide)
    assert points[col].between(*X_METRIC["limits"], inclusive="neither").all()
    assert points.median_reduction_pct.between(*LAYOUT["trajectory_ylim"], inclusive="neither").all()
    for model, group in points.groupby("model", sort=False):
        p = group[group.common].sort_values("step")
        color = STYLE["colors"][model]
        marker, size = STYLE["markers"][model]
        x, y = p[col].to_numpy(), p.median_reduction_pct.to_numpy()
        ax.plot(x, y, color=color, lw=0.95, marker="o", ms=2.75, mfc="white", mew=0.8,
                markevery=slice(1, None))
        # Place an arrow on the first measured segment in log-space display coordinates.
        frac = np.array([0.38, 0.62])
        xx, yy = x[0]*(x[1]/x[0])**frac, y[0]+(y[1]-y[0])*frac
        ax.annotate("", (xx[1], yy[1]), (xx[0], yy[0]),
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=7.3, lw=0.8, color=color,
                                    shrinkA=0, shrinkB=0))
        r = group.loc[group.reported].iloc[0]
        ax.plot(r[col], r.median_reduction_pct, marker=marker, ms=size+0.8, mec="white", mew=0.5,
                mfc=color, ls="", zorder=5)
    shape, size = STYLE["markers"]["pretrained"]
    ax.plot(1, 0, marker=shape, ms=size+0.6, color=STYLE["colors"]["pretrained"],
            mec="white", mew=0.5, zorder=5)


def differential(frame, bins):
    spec = LAYOUT["steps"]
    x, y, w, h = plot_bounds(frame, "b")
    split = h * spec["heights"][1] / sum(spec["heights"])
    bottom = frame.inset_axes([x, y, w, split])
    top = frame.inset_axes([x, y+split, w, h-split], sharex=bottom)
    top.set(ylim=spec["ratio_ylim"], ylabel=r"$\sigma_{\rm unf}/\sigma_{\rm unf}^{\rm MC\,\nu}$")
    top.yaxis.set_major_locator(MultipleLocator(0.2))
    top.yaxis.set_minor_locator(MultipleLocator(0.05))
    top.spines["bottom"].set_visible(False)
    top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    xlabel, labels = BINS["xlabels"][OBS]
    masses = BINS["mtt_labels"]
    edges = np.arange(len(bins)+1)
    bottom.set(ylim=spec["gain_ylim"], xlim=(0, len(bins)), xlabel=xlabel, ylabel="Reduction [%]")
    bottom.set_xticks(edges[:-1]+0.5, labels * len(masses), rotation=spec["angle"],
                      ha="right", rotation_mode="anchor", fontsize=spec["label_pt"])
    bottom.set_xticks(edges, minor=True)
    bottom.tick_params(axis="x", which="minor", top=False)
    width_pt = w * frame.get_position().width * frame.figure.get_figwidth() * 72
    label_x = -spec["label_offset_pt"] / width_pt
    for ax in (top, bottom):
        ax.yaxis.set_label_coords(label_x, 0.5)
        ax.yaxis.label.set_va("center")
        ax.tick_params(axis="x", which="major", length=0)
        for edge in edges[len(labels):-1:len(labels)]:
            ax.axvline(edge, color="0.52", lw=0.55, ls=(0, (3.2, 2.4)), zorder=0)
    bottom.yaxis.set_major_locator(MultipleLocator(2))
    bottom.yaxis.set_minor_locator(MultipleLocator(1))
    bottom.axhline(0, color="0.62", lw=0.6, zorder=0)
    for i, label in enumerate(masses):
        top.text((i+0.5)/len(masses), 0.91, label, ha="center", va="center",
                 transform=top.transAxes, fontsize=spec["label_pt"])
    assert set(spec["linestyles"]) == {"pretrained", *(run[1] for run in RUNS.values())}
    for model, style in spec["linestyles"].items():
        kw = dict(edges=edges, baseline=None, color=STYLE["colors"][model], ls=style, lw=spec["linewidth"])
        ratio = bins[f"ratio_{model}_to_mcnu"]
        assert ratio.between(*spec["ratio_ylim"], inclusive="neither").all()
        top.stairs(ratio, **kw)
        if model != "pretrained":
            gain = bins[f"reduction_{model}_pct"]
            assert gain.between(*spec["gain_ylim"], inclusive="neither").all()
            bottom.stairs(gain, **kw)


def bar_style(training, color):
    if training == "DGPO":
        return dict(facecolor=color, edgecolor="none")
    spec = LAYOUT["bars"]
    return dict(facecolor="white", edgecolor=color, hatch=spec["hatch"], linewidth=spec["outline_pt"])


def broken_bar(ax, bar):
    """Clip the painted portion only. Keep the underlying Table V height."""
    spec = LAYOUT["bars"]
    end = spec["visible_end"]
    bar.set_clip_path(Rectangle((bar.get_x(), end), bar.get_width(), -end, transform=ax.transData))
    x = bar.get_x() + bar.get_width()/2
    dx = bar.get_width()*0.56
    for mid in (0.48*end, 0.72*end):
        ax.plot([x-dx, x+dx], [mid-2.0, mid+2.0], lw=1.55, color="white", solid_capstyle="butt")
    ax.text(x, spec["label_y"], f"{bar.get_height():.1f}%".replace("-", "−"),
            ha="center", va="center", fontsize=7.5)


def comparison(frame, table):
    spec = LAYOUT["bars"]
    methods = ("DGPO", "PIDM")
    colors = [STYLE["colors"][v[1]] for v in RUNS.values()]
    keys = [tuple(Patch(**bar_style(method, color)) for color in colors) for method in methods]
    frame.legend(keys, methods, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncols=2,
                 handler_map={tuple: HandlerTuple(ndivide=None, pad=0.18)}, fontsize=LAYOUT["key_pt"],
                 **{**STYLE["legend_style"], "handlelength": 2.6})
    x0, y0, w, h = plot_bounds(frame, "c")
    gap = spec["gap_pt"] / (frame.get_position().width * frame.figure.get_figwidth() * 72)
    width = (w-gap)/2
    bw = spec["width"]
    spacing = bw + spec["within_pair"]
    stride = bw + spacing + spec["pair_gap"]
    drawn, truncated = set(), set()
    for j, (title, metrics, limits, major, minor) in enumerate(spec["charts"]):
        ax = frame.inset_axes([x0 + j*(width+gap), y0, width, h])
        centers = np.arange(len(metrics))
        ax.set(ylim=limits, xlim=(-spec["side_margin"], centers[-1]+spec["side_margin"]))
        ax.set_title(title, fontsize=STYLE["typography"]["axes.labelsize"], pad=4)
        ax.set_xticks(centers, [spec["labels"][metric] for metric in metrics])
        ax.tick_params(axis="x", which="both", length=0)
        ax.yaxis.set_major_locator(MultipleLocator(major))
        ax.yaxis.set_minor_locator(MultipleLocator(minor))
        ax.axhline(0, lw=0.65, color="0.35", zorder=0)
        for i, (group, (_, model, _, _)) in enumerate(RUNS.items()):
            offset = (i - (len(RUNS)-1)/2) * stride
            for k, method in enumerate(methods):
                positions = centers + offset + (k-0.5)*spacing
                values = table.loc[(group, method), metrics].to_numpy()
                bars = ax.bar(positions, values, width=bw, **bar_style(method, STYLE["colors"][model]))
                for metric, bar in zip(metrics, bars):
                    key = (group, method, metric)
                    value = bar.get_height()
                    assert value == table.loc[(group, method), metric] and value <= limits[1]
                    drawn.add(key)
                    if value < limits[0]:
                        assert key in spec["breaks"]
                        broken_bar(ax, bar)
                        truncated.add(key)
                    elif value == 0:
                        bar.set_visible(False)
    assert len(drawn) == table.size and truncated == spec["breaks"]


def render(out, table, points, bins):
    fig = plt.figure(figsize=figsize(LAYOUT["width_mm"], sum(LAYOUT["row_mm"])))
    gs = GridSpec(3, 2, figure=fig, left=0, right=1, top=1, bottom=0, hspace=0,
                  height_ratios=LAYOUT["row_mm"], width_ratios=LAYOUT["top_widths"],
                  wspace=LAYOUT["top_gap"])
    frames = {k: fig.add_subplot(s) for k, s in
              (("legend", gs[0, :]), ("a", gs[1, 0]), ("b", gs[1, 1]), ("c", gs[2, :]))}
    for name, ax in frames.items():
        ax.set_axis_off()
        if name != "legend":
            letter(ax, name)
    legend(frames["legend"])
    trajectory(frames["a"], points)
    differential(frames["b"], bins)
    comparison(frames["c"], table)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{STEM}.{ext}")
    for key, ax in frames.items():
        for other in frames.values():
            other.set_visible(other is ax)
        bbox = ax.get_position().transformed(fig.transFigure).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(out / f"{STEM}_{key}.pdf", bbox_inches=bbox)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=repo_path("output/figure3"))
    parser.add_argument("--manuscript", type=Path, help="Validate the archived Table V against main.tex")
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    table, points, bins, checks = load(args.manuscript)
    points.to_csv(out / "trajectories.csv", index=False)
    bins.to_csv(out / "leading-top-bins.csv", index=False)
    checks.to_csv(out / "validation.csv", index=False)
    for source in repo_path("manuscript/figure3").glob("*.tex"):
        if source.parent != out.resolve():
            copyfile(source, out / source.name)
    typography = {**STYLE["typography"], "hatch.linewidth": LAYOUT["bars"]["hatch_width_pt"]}
    with BASE_STYLE.context(), plt.rc_context(typography):
        render(out, table, points, bins)


if __name__ == "__main__":
    main()
