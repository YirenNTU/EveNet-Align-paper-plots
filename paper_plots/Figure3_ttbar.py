"""Show DGPO selection trajectories and locked ttbar evaluation measurements."""
import argparse
from pathlib import Path
from shutil import copyfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, MultipleLocator, NullFormatter

from config import BASE_STYLE
from figure3_config import BINS, LAYOUT, OBS, STEP_MODELS, STYLE, X_METRIC
from figures.common import figsize, repo_path, signed
from figures.ttbar_figure3_data import load

STEM = "Figure3_ttbar"


def legend(ax):
    handles = []
    stroke = STYLE["swatch_outline"]
    for model in STEP_MODELS:
        color = STYLE["colors"][model]
        edge = np.array(to_rgb(color)) * stroke["brightness"]
        handles.append(Patch(facecolor=color, edgecolor=edge, linewidth=stroke["width_pt"]))
    ax.legend(handles, [STYLE["labels"][m] for m in STEP_MODELS], loc="center", ncols=len(handles),
              fontsize=LAYOUT["key_pt"], **STYLE["legend_style"])


def plot_bounds(frame, code):
    width, height = frame.get_position().size * frame.figure.get_size_inches() * 72
    left, bottom, right, top = LAYOUT["plot_margin_pt"][code]
    return left/width, bottom/height, 1-(left+right)/width, 1-(bottom+top)/height


def letter(frame, code):
    frame.annotate(f"({code})", (0, 1), xycoords="axes fraction", xytext=(1.5, -2.7),
                   textcoords="offset points", ha="left", va="top", weight="bold",
                   fontsize=LAYOUT["letter_pt"])
    frame.annotate(LAYOUT["subsets"][code], (0, 1), xycoords="axes fraction", xytext=(20, -3.3),
                   textcoords="offset points", ha="left", va="top", fontsize=LAYOUT["heatmap"]["label_pt"])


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
    guide = LAYOUT["guide"]
    ax.axvline(1, **guide)
    ax.axhline(0, **guide)
    assert points[col].between(*X_METRIC["limits"], inclusive="neither").all()
    assert points.median_reduction_pct.between(*LAYOUT["trajectory_ylim"], inclusive="neither").all()
    for model, group in points.groupby("model", sort=False):
        p = group[group.displayed].sort_values("step")
        color = STYLE["colors"][model]
        marker, size = STYLE["markers"][model]
        x, y = p[col].to_numpy(), p.median_reduction_pct.to_numpy()
        pick = np.flatnonzero(p.reported).item()
        for portion, alpha in [(slice(pick, None), LAYOUT["after_selection_alpha"]),
                               (slice(0, pick+1), 1)]:
            ax.plot(x[portion], y[portion], color=color, ls="-", lw=0.9, marker="o",
                    ms=2.6, mfc="white", mew=0.75, markevery=slice(1, None), alpha=alpha)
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
    top.yaxis.set_major_locator(MultipleLocator(spec["ratio_tick"]))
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
            ax.axvline(edge, **LAYOUT["guide"])
    bottom.yaxis.set_major_locator(MultipleLocator(spec["gain_tick"]))
    bottom.yaxis.set_minor_locator(MultipleLocator(1))
    bottom.axhline(0, color="0.62", lw=0.6, zorder=0)
    for i, label in enumerate(masses):
        top.text((i+0.5)/len(masses), 0.91, label, ha="center", va="center",
                 transform=top.transAxes, fontsize=spec["label_pt"])
    for model in STEP_MODELS:
        kw = dict(edges=edges, baseline=None, color=STYLE["colors"][model], lw=spec["linewidth"])
        ratio = bins[f"ratio_{model}_to_mcnu"]
        assert ratio.between(*spec["ratio_ylim"], inclusive="neither").all()
        top.stairs(ratio, **kw)
        if model != "pretrained":
            gain = bins[f"reduction_{model}_pct"]
            assert gain.between(*spec["gain_ylim"], inclusive="neither").all()
            bottom.stairs(gain, **kw)


def color_key(frame, mesh, center, values, spec):
    """Place a vector color scale below its metric block in physical points."""
    width, height = spec["scale_size"]
    y = frame.get_ylim()[0] - spec["scale_bottom"]
    x = center - width/2
    bar = frame.inset_axes([x, y-height/2, width, height], transform=frame.transData)
    cb = frame.figure.colorbar(mesh, cax=bar, orientation="horizontal")
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(0.4)
    cb.outline.set_linewidth(0.35)
    cb.outline.set_edgecolor(spec["rule"])
    lo, hi = mesh.get_clim()
    labels = [("≤" if values.min() < lo else "") + f"−{abs(lo):g}", "0",
              ("≥" if values.max() > hi else "") + f"{hi:g}"]
    cb.set_ticks([lo, 0, hi], labels=labels)
    bar.tick_params(which="both", length=0, pad=2.4, labelsize=spec["scale_pt"])
    for pos, label, align in [(x-4, "Worse", "right"), (x+width+4, "Better", "left")]:
        frame.text(pos, y, label, ha=align, va="center", fontsize=spec["scale_pt"])


def comparison(frame, table):
    spec = LAYOUT["heatmap"]
    width, height = frame.get_position().size * frame.figure.get_size_inches() * 72
    frame.set(xlim=(0, width), ylim=(height, 0))
    left, bottom, right, top = LAYOUT["plot_margin_pt"]["c"]
    groups = {name: group.droplevel("training") for name, group in table.groupby(level="training", sort=False)}
    gap, pad = spec["group_gap"], spec["method_gap"]
    blocks = spec["blocks"]
    block_width = (width - left - right - gap*(len(blocks)-1))/len(blocks)
    row_height = (height - top - bottom - pad*(len(groups)-1))/len(table)
    cmap = LinearSegmentedColormap.from_list("reduction", spec["colors"], N=257)
    assert [metric for _, columns, _ in blocks for metric in columns] == list(table.columns)
    row_edges = {}

    split, inset = spec["training_width"], spec["rule_inset"]
    tx, gx = split/2, (split+left)/2
    for x, label in [(tx, "Training"), (gx, "Guidance")]:
        frame.text(x, spec["column_y"], label, ha="center", va="center", fontsize=spec["label_pt"])
    y = top
    for method, group in groups.items():
        rows = row_edges[method] = y + np.arange(len(group)+1)*row_height
        if y > top:
            frame.hlines(rows[0]-pad/2, inset, left-inset, color=spec["rule"], lw=0.4)
        frame.text(tx, rows.mean(), method, ha="center", va="center",
                   fontsize=LAYOUT["key_pt"], weight="bold")
        for k, name in enumerate(group.index):
            frame.text(gx, rows[k]+row_height/2, name, ha="center", va="center", fontsize=spec["label_pt"])
        y = rows[-1] + pad

    for j, (title, columns, limits) in enumerate(blocks):
        x = left + j*(block_width+gap)
        center = x + block_width/2
        edges = np.linspace(x, x+block_width, len(columns)+1)
        centers = (edges[1:] + edges[:-1])/2
        frame.text(center, spec["heading_y"], title, ha="center", va="center",
                   fontsize=STYLE["typography"]["axes.labelsize"])
        frame.hlines(spec["rule_y"], x, x+block_width, color=spec["rule"], lw=0.45)
        for cx, column in zip(centers, columns):
            frame.text(cx, spec["column_y"], spec["labels"][column], ha="center", va="center",
                       fontsize=spec["label_pt"])
        norm = TwoSlopeNorm(vmin=limits[0], vcenter=0, vmax=limits[1])
        for method, rows in row_edges.items():
            values = groups[method][columns].to_numpy()
            mesh = frame.pcolormesh(edges, rows, values, cmap=cmap, norm=norm,
                                    edgecolors=spec["grid"], linewidth=0.65)
            for k, row in enumerate(values):
                for cx, value in zip(centers, row):
                    frame.text(cx, rows[k]+row_height/2, signed(value, 1).lstrip("+"),
                               ha="center", va="center", fontsize=spec["value_pt"], color=spec["ink"])
        color_key(frame, mesh, center, table[columns].to_numpy(), spec)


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
    parser.add_argument("--manuscript", type=Path, help="Compare the manuscript table with the evaluation results")
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    table, points, bins, checks = load(args.manuscript)
    points.to_csv(out / "trajectories.csv", index=False)
    bins.to_csv(out / "leading-top-bins.csv", index=False)
    if args.manuscript:
        changed = checks.manuscript_pct.notna() & checks.manuscript_pct.ne(checks.display_pct)
        print(f"{changed.sum()} of {checks.manuscript_pct.count()} manuscript entries differ from the evaluation.")
        checks.loc[checks.manuscript_pct.notna()].assign(changed=changed).to_csv(
            out / "manuscript-comparison.csv", index=False)
        checks = checks.drop(columns="manuscript_pct")
    checks.to_csv(out / "validation.csv", index=False)
    table.to_csv(out / "heatmap.csv", float_format="%.1f")
    for source in repo_path("manuscript/figure3").glob("*.tex"):
        if source.parent != out.resolve():
            copyfile(source, out / source.name)
    with BASE_STYLE.context(), plt.rc_context(STYLE["typography"]):
        render(out, table, points, bins)


if __name__ == "__main__":
    main()
