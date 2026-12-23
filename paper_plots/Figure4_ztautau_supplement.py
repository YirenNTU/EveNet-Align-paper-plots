"""Draw the archived spin diagnostics and their independently placeable REVTeX components."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from config import BASE_STYLE
from figure4_supplement_config import (BIAS, CORRELATIONS, INJECTIONS, LAYOUT, MARKERS, OBSERVABLES,
                            OVERLAP, PRINT, RUNS, STYLE)
from figures.common import figsize, repo_path, signed
from figures.ztautau_supplement_data import holdout, load, polarization
from styles.style import MM, tau_label

STEM = "Figure4_ztautau"


def swatch(model):
    stroke = STYLE["swatch_outline"]
    color = STYLE["colors"][model]
    edge = np.array(to_rgb(color)) * stroke["brightness"]
    return Patch(facecolor=color, edgecolor=edge, linewidth=stroke["width_pt"])


def legend(frame, truth=True, step=None):
    handles, labels = [], []
    if truth:
        handles.append(Patch(facecolor=STYLE["colors"]["target"], edgecolor="black", lw=LAYOUT["b"]["truth_lw"]))
        labels.append(BIAS["curves"]["target"])
    for model in RUNS:
        handles.append(swatch(model))
        labels.append(STYLE["labels"][model])
    if step is not None:
        handles.append(Line2D([], [], color="0.2", **LAYOUT["holdout"]))
        labels.append(f"Holdout at {step:,.0f} updates")
    frame.legend(handles, labels, loc="center", ncols=len(handles),
                 fontsize=PRINT["legend_pt"], **STYLE["legend_style"])


def plot_area(frame, code, margin=None, letter=True):
    """Use physical points for the margins and gaps in each independently exported frame."""
    width, height = frame.get_position().size * frame.figure.get_size_inches() * 72
    frame.set(xlim=(0, width), ylim=(0, height))
    if letter:
        frame.text(1.5, height-2.7, f"({code})", weight="bold", fontsize=PRINT["letter_pt"], va="top")
    left, bottom, right, top = margin or LAYOUT[code]["margin"]
    return left, bottom, width-left-right, height-bottom-top


def ticks(axis, major, minor):
    axis.set_major_locator(MultipleLocator(major))
    axis.set_minor_locator(MultipleLocator(minor))


def precision(frame, overview, result):
    spec = LAYOUT["a"]
    ax = frame.inset_axes(plot_area(frame, "a"), transform=frame.transData)
    ax.set(xlim=spec["xlim"], ylim=spec["ylim"], xlabel=r"Policy updates [$10^3$]",
           ylabel="Uncertainty reduction [%]")
    ticks(ax.xaxis, *spec["xticks"])
    ticks(ax.yaxis, *spec["yticks"])
    ax.axhline(0, **LAYOUT["guide"])
    steps = overview.index.to_numpy()/1000
    curves = spec["curves"]
    for i, (name, (label, color)) in enumerate(curves.items()):
        values = overview[name].to_numpy()
        assert spec["ylim"][0] < values.min() and values.max() < spec["ylim"][1]
        if name + "_min" in overview:
            lo, hi = (overview[name + suffix].to_numpy() for suffix in ("_min", "_max"))
            assert spec["ylim"][0] < lo.min() and hi.max() < spec["ylim"][1]
            ax.fill_between(steps, lo, hi, color=color, alpha=spec["band_alpha"], lw=0)
        ax.plot(steps, values, color=color, lw=PRINT["line_lw"])
        ax.plot(result.step/1000, result[name], color=color, **LAYOUT["holdout"])
        ax.text((i+0.5)/len(curves), spec["label_y"], f"{label}\n{signed(result[name], 1)}%",
                transform=ax.transAxes, va="top", ha="center", fontsize=spec["annotation_pt"],
                color=color, linespacing=1.1)


def angular_grid(variant):
    """Return the display order independently of any measured performance."""
    groups = BIAS["groups"]
    if variant == "compact":
        return [[(OVERLAP["compact_sample"], group) for group in groups]]
    return [[(sample, group) for sample in INJECTIONS] for group in groups]


def horizontal_space(spec, ncols):
    """Width of margins and column gaps in mm."""
    left, _, right, _ = spec["margin"]
    return (left + right + (ncols-1)*spec["column_gap"]) / (MM * 72)


def square_grid_height(width, spec, nrows, ncols):
    """Height in mm for square axes with margins and gutters specified in points."""
    _, bottom, _, top = spec["margin"]
    side = (width - horizontal_space(spec, ncols)) / ncols
    return nrows*side + (top + bottom + (nrows-1)*spec["row_gap"]) / (MM * 72)


def angular_layout(variant):
    spec = LAYOUT["b"]
    if variant in ("full", "appendix"):
        spec = {**spec, **spec["full"]}
    if variant == "appendix":
        return spec
    l, b, r, t = spec["margin"]
    return {**spec, "margin": (l, b, r, t+spec["heading_space"])}


def angular_height(width, variant):
    rows = angular_grid(variant)
    return square_grid_height(width, angular_layout(variant), len(rows), len(rows[0]))


def angular(frame, data, metrics, variant):
    """Show signed densities and two model-to-truth distances per injection."""
    spec = angular_layout(variant)
    side_titles = "titles" in spec
    compact = variant == "compact"
    rows = angular_grid(variant)
    scale = "large" if variant in ("compact", "appendix") else "density"
    limits, yticks = spec[scale + "_range"], spec[scale + "_ticks"]
    x, y, w, h = plot_area(frame, "b", spec["margin"], letter=variant != "appendix")
    if variant != "appendix":
        frame.text(20, frame.get_ylim()[1]-3, f"Polarization test at {RUNS['hybrid'][0]:,} updates",
                   va="top", fontsize=spec["heading_pt"])
    dx, dy = spec["column_gap"], spec["row_gap"]
    width = (w + dx) / len(rows[0]) - dx
    height = (h + dy) / len(rows) - dy
    score = spec["scores"]["w1" if variant == "w1" else "tv"]
    inset_x, inset_y = score["inset"]
    size = STYLE["typography"]["axes.labelsize"]
    for row, pairs in enumerate(rows):
        bottom = y + (len(rows) - 1 - row) * (height + dy)
        show_xlabel = not side_titles or row == len(rows)-1
        for col, (sample, group) in enumerate(pairs):
            left = x + col * (width + dx)
            ax = frame.inset_axes([left, bottom, width, height], transform=frame.transData)
            bins = data.xs((sample, group), level=("sample", "group")).sort_index()
            edges = np.r_[bins.low, bins.high.iloc[-1]]
            density = bins[list(BIAS["curves"])].div(np.diff(edges), axis=0)
            assert density.max().max() < limits[1]
            ax.stairs(density.target, edges, fill=True, facecolor=STYLE["colors"]["target"],
                      edgecolor="black", lw=spec["truth_lw"])
            for n, model in enumerate(RUNS):
                ax.stairs(density[model], edges, color=STYLE["colors"][model],
                          lw=spec["model_lw"][model], baseline=None)
                column = OVERLAP["metric_columns"][model] + "_" + score["key"]
                value = metrics.loc[(sample, group), column]
                label = f"{score['label']}\u2009=\u2009{value:.{score['digits']}f}{score['unit']}"
                color = np.array(to_rgb(STYLE["colors"][model])) * spec["text_brightness"][model]
                ax.annotate(label, xy=(0, 1), xycoords="axes fraction",
                            xytext=(inset_x, -inset_y - n*score["pitch"]),
                            textcoords="offset points", va="top", color=color, fontsize=score["size"])
            ax.set(xlim=(edges[0], edges[-1]), ylim=limits, yticks=yticks)
            ticks(ax.xaxis, 1, 0.2)
            ax.tick_params(labelleft=col == 0, labelbottom=show_xlabel)
            if row == 0:
                title = BIAS["group_titles"][group] if compact else rf"$P={INJECTIONS[sample]:+g}$"
                ax.set_title(title, fontsize=size, pad=4)
            if col == 0:
                ax.set_ylabel("Density")
        if side_titles:
            titles = BIAS["group_titles"] if variant == "appendix" else spec["titles"]
            frame.text(x+w+9, bottom+height/2, titles[pairs[0][1]],
                       rotation=270, ha="center", va="center", fontsize=size)
        if show_xlabel:
            label = BIAS["xlabel"]
            if compact:
                label += rf"  ($P={INJECTIONS[OVERLAP['compact_sample']]:+g}$)"
            elif not side_titles:
                label += " for " + OVERLAP["decay_label"][pairs[0][1]]
            frame.text(x+w/2, bottom-y+LAYOUT["xlabel_y"], label, ha="center", va="bottom", fontsize=size)


def bias(frame, data):
    spec = LAYOUT["bias"]
    x, y, w, h = plot_area(frame, "bias", letter=False)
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


def correlations(frame, history, result):
    spec = LAYOUT["c"]
    x, y, w, h = plot_area(frame, "c")
    n = int(np.sqrt(len(CORRELATIONS)))
    assert n*n == len(CORRELATIONS)
    dx = spec["column_gap"]
    width = height = (w-(n-1)*dx)/n
    dy = (h - n*height) / (n-1)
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
        ax.plot(steps, gain, color=color, lw=PRINT["line_lw"])
        ax.plot(result.step/1000, result[name], color=color, **LAYOUT["holdout"])
        ax.text(0.047, 0.91, signed(result[name], 1)+"%", transform=ax.transAxes, va="top",
                fontsize=spec["annotation_pt"])
    size = STYLE["typography"]["axes.labelsize"]
    frame.text(x+w/2, LAYOUT["xlabel_y"], r"Policy updates [$10^3$]", ha="center", va="bottom", fontsize=size)
    frame.text(x-26, y+h/2, "Uncertainty reduction [%]", rotation=90, ha="center", va="center", fontsize=size)


def render(out, overview, shapes, metrics, history, result, variant="main"):
    n = int(np.sqrt(len(CORRELATIONS)))
    total = LAYOUT["width_mm"]
    fractions = LAYOUT["left_fraction"]
    left = total * fractions.get(variant, fractions["main"])
    right = total - left
    b_height = angular_height(left, variant)
    c_height = square_grid_height(right, LAYOUT["c"], n, n)
    a_height = max(LAYOUT["a"]["min_height_mm"], c_height - b_height)
    rows = (LAYOUT["legend_mm"], a_height, b_height)
    fig = plt.figure(figsize=figsize(LAYOUT["width_mm"], sum(rows)))
    gs = GridSpec(3, 2, figure=fig, left=0, right=1, top=1, bottom=0, hspace=0,
                  height_ratios=rows, width_ratios=(left, right), wspace=0)
    frames = {k: fig.add_subplot(s) for k, s in
              (("legend", gs[0, :]), ("a", gs[1, 0]), ("b", gs[2, 0]), ("c", gs[1:, 1]))}
    for frame in frames.values():
        frame.set_axis_off()
    legend(frames["legend"], step=result.step)
    precision(frames["a"], overview, result)
    angular(frames["b"], shapes, metrics, variant)
    correlations(frames["c"], history, result)
    suffix = "" if variant == "main" else f"_{variant}"
    formats = ("pdf", "png") if variant == "main" else ("pdf",)
    for ext in formats:
        fig.savefig(out / f"{STEM}{suffix}.{ext}")
    for key, frame in frames.items():
        if suffix and key != "b":
            continue
        for other in frames.values():
            other.set_visible(other is frame)
        bounds = frame.get_position().transformed(fig.transFigure).transformed(fig.dpi_scale_trans.inverted())
        for ext in formats:
            fig.savefig(out / f"{STEM}_{key}{suffix}.{ext}", bbox_inches=bounds)
    plt.close(fig)


def supplements(out, shapes, metrics, fits):
    """Give each standalone supplement its own legend and omit the main figure's panel letters."""
    appendix_rows = (LAYOUT["legend_mm"], angular_height(LAYOUT["width_mm"], "appendix"))
    for name, width, rows in (
        ("polarization_appendix", LAYOUT["width_mm"], appendix_rows),
        ("fit_bias_supplement", LAYOUT["bias"]["width_mm"], LAYOUT["bias"]["row_mm"]),
    ):
        fig, (key, body) = plt.subplots(2, 1, figsize=figsize(width, sum(rows)),
                                       gridspec_kw=dict(height_ratios=rows, left=0, right=1,
                                                        bottom=0, top=1, hspace=0))
        key.set_axis_off()
        body.set_axis_off()
        if name == "polarization_appendix":
            legend(key)
            angular(body, shapes, metrics, "appendix")
        else:
            legend(key, truth=False)
            bias(body, fits)
        fig.savefig(out / f"Figure4_{name}.pdf")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=repo_path("output/figure4/supplement"))
    out = parser.parse_args().output
    out.mkdir(exist_ok=True, parents=True)
    points, fits, history, overview = load()
    result = holdout(history)
    result.to_frame().T.astype({"step": int, "events": int}).to_csv(out / "holdout.csv", index=False)
    overview.to_csv(out / "precision-overview.csv")
    shapes, metrics, validation = polarization()
    shapes.to_csv(out / "polarization-bins.csv")
    metrics.to_csv(out / "polarization-metrics.csv")
    (out / "polarization-summary.json").write_text(json.dumps(validation, indent=2) + "\n")
    points.to_csv(out / "concurrence.csv")
    fits.to_csv(out / "injections.csv", index=False)
    history.to_csv(out / "spin-reductions.csv")
    for source in repo_path("manuscript/figure4/supplement").glob("*.tex"):
        if source.parent != out.resolve():
            copyfile(source, out / source.name)
    with BASE_STYLE.context(), plt.rc_context(STYLE["typography"]):
        for variant in ("main", "compact", "full", "w1"):
            render(out, overview, shapes, metrics, history, result, variant)
        supplements(out, shapes, metrics, fits)


if __name__ == "__main__":
    main()
