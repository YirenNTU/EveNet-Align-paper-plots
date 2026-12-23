"""Calibrated spin response, pulls, coverage and precision in simulated Z to tau pairs."""
import argparse
from pathlib import Path
from shutil import copyfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.markers import TICKLEFT, TICKRIGHT
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import offset_copy

from config import BASE_STYLE
from figure4_config import (BASELINE, CHECK_BOTTOM, CHECK_HEIGHT, COEFFICIENTS, COMBINED,
                            GRID, GROUP, LAYOUT, MODELS, PAIR_OFFSETS, PRINT, STYLE)
from figures.common import repo_path, savefig
from figures.tau_validation import number
from figures.ztautau_figure4_data import load
from styles.result_plot import soften
from styles.style import MM, TAU_B, tau_label

STEM = "Figure4_ztautau"


def marker(method, size, version=None, color=None):
    _, model_color, shape = MODELS[method]
    color = color or model_color
    filled = method != BASELINE if version is None else version == "calibrated"
    return dict(marker=shape, ms=size, color=color, mfc=color if filled else "white",
                mew=0.85 if method == BASELINE else 0.6)


def legend(frame):
    handles = [Line2D([], [], **marker(method, size), lw=1, label=MODELS[method][0])
               for method, size in zip(MODELS, LAYOUT["measurements"]["marker_pt"])]
    handles.append(Line2D([], [], label="Ideal response", **LAYOUT["grid"]["ideal"]))
    for key in PAIR_OFFSETS:
        line = {**LAYOUT["precision"][key], "color": LAYOUT["status_legend_color"]}
        handles.append(Line2D([], [], label=key.capitalize(), marker="o", ms=3.6,
                              mfc="white" if key == "uncalibrated" else line["color"], **line))
    frame.legend(handles=handles, loc="center", ncols=len(handles), fontsize=PRINT["legend_pt"],
                 **{**STYLE["legend_style"], "handlelength": 1.95, "columnspacing": 1.25})


def check_bounds(values, errors, bounds):
    if not ((values-errors > bounds[0]) & (values+errors < bounds[1])).all():
        raise ValueError(f"Measurement or error bar outside {bounds}")


def axes(frame, bounds, spec, label, layout):
    ax = frame.inset_axes(bounds, transform=frame.transData)
    ax.set(yticks=spec["ticks"], ylim=spec["ylim"])
    ax.yaxis.set_major_formatter(number)
    ax.tick_params(labelleft=bool(label))
    if label:
        frame.text(layout["ylabel_x"], bounds[1]+bounds[3]/2, label, rotation=90, ha="center",
                   va="center", linespacing=1.05, fontsize=layout.get("label_pt", STYLE["typography"]["axes.labelsize"]))
    return ax


def draw_points(ax, p, method, key, grid, i):
    # The two vertical strokes meet at the actual shift. Half-caps keep paired
    # errors distinguishable without displacing either marker or the fit.
    x = p.true_shift.to_numpy()
    extent = np.array([x.min(), x.max()])
    line = p.fit_intercept.iloc[0] + p.fit_slope.iloc[0] * extent
    if key == "fitted_shift":
        line += extent
    fit_color = soften(MODELS[method][1], grid["fit_alpha"])
    ax.plot(extent, line, color=fit_color, lw=grid["fit_lw"], solid_capstyle="butt")
    lw = grid["error_lw"]
    _, caps, bars = ax.errorbar(x, p[key], yerr=p.se, ls="none", elinewidth=lw, zorder=3+i,
                                capsize=grid["cap_pt"]/2, **marker(method, grid["marker_pt"][i]))
    for cap in caps:
        cap.set_marker((TICKLEFT, TICKRIGHT)[i])
    bars[0].set_transform(offset_copy(ax.transData, ax.figure, x=(i-0.5)*lw, units="points"))


def response(frame, bias):
    grid = LAYOUT["grid"]
    width, height = frame.get_xlim()[1], frame.get_ylim()[1]
    left, bottom = LAYOUT["left"], grid["bottom"]
    right, top = width-LAYOUT["right"], height-grid["top"]
    nrows, ncols = len(GRID), len(GRID[0])
    w, h = (right-left)/ncols, (top-bottom)/nrows
    low = grid["bias_fraction"]*h
    # Draw each shared edge once, with continuous dash spacing across the grid.
    rows = np.linspace(top, bottom, nrows+1)[1:]
    frame.vlines(np.linspace(left, right, ncols+1)[1:-1], bottom, top, **grid["divider"])
    frame.hlines(rows[:-1], left, right, **grid["divider"])
    frame.hlines(rows+low, left, right, **grid["bias_divider"])
    frame.add_patch(Rectangle((left, bottom), right-left, top-bottom, fill=False,
                              edgecolor="black", lw=grid["spine_pt"]))
    check_bounds(bias.true_shift, 0, grid["xlim"])
    for key in ("fitted_shift", "bias"):
        check_bounds(bias[key], bias.se, grid[key]["ylim"])
    groups = bias.groupby(["poi", "method"])
    for row, names in enumerate(GRID):
        y = rows[row]
        for col, poi in enumerate(names):
            x = left+col*w
            for key, base, size in (("fitted_shift", y+low, h-low), ("bias", y, low)):
                spec = grid[key]
                label = spec["label"]+"\n"+r"[$\sigma_{\mathrm{ref}}$]" if col == 0 else ""
                ax = axes(frame, (x, base, w, size), spec, label, grid)
                ax.set(xticks=grid["xticks"], xlim=grid["xlim"])
                ax.set_frame_on(False)
                ax.minorticks_off()
                last = key == "bias" and row == nrows-1
                ax.tick_params(left=col == 0, right=col == ncols-1, top=key == "fitted_shift" and row == 0,
                               bottom=last, labelbottom=last, length=2.5, width=grid["spine_pt"])
                if key == "fitted_shift":
                    ax.plot(grid["xlim"], grid["xlim"], **grid["ideal"])
                    ax.text(0.065, 0.9, tau_label(poi), transform=ax.transAxes, va="top",
                            fontsize=LAYOUT["coefficient_pt"])
                else:
                    ax.axhline(0, **{**grid["ideal"], "lw": spec["zero_lw"]})
                for i, method in enumerate(MODELS):
                    draw_points(ax, groups.get_group((poi, method)), method, key, grid, i)
    frame.text((left+right)/2, 8.5, r"True shift [$\sigma_{\mathrm{ref}}$]",
               ha="center", va="center", fontsize=STYLE["typography"]["axes.labelsize"])


def strip(frame, code, spec):
    left = LAYOUT["left"]
    width = frame.get_xlim()[1]-left-LAYOUT["right"]
    ax = axes(frame, (left, CHECK_BOTTOM[code], width, CHECK_HEIGHT), spec, spec["label"], LAYOUT)
    ax.yaxis.set_minor_locator(MultipleLocator(spec["minor"]))
    x = np.arange(len(COEFFICIENTS))
    ax.set_xlim(-0.5, len(x)-0.5)
    ax.set_xticks(x, [tau_label(k) for k in COEFFICIENTS])
    ax.tick_params(axis="x", length=0, labelbottom=code == "d", labelsize=LAYOUT["coefficient_pt"])
    for boundary in range(GROUP, len(x), GROUP):
        rule = LAYOUT["separator"]
        if boundary == len(TAU_B):
            rule = {**rule, **LAYOUT["polarization_boundary"]}
        ax.axvline(boundary-0.5, **rule)
    ax.axhline(spec["ref"], **{**LAYOUT["guide"], **spec.get("guide", {})})
    return ax, x


def pull_summary(frame, pulls):
    spec, style = LAYOUT["pull"], LAYOUT["measurements"]
    ax, x = strip(frame, "b", spec)
    ax.axhspan(*spec["band"], color=spec["shade"], lw=0, zorder=-1)
    check_bounds(pulls["mean"], pulls.width, spec["ylim"])
    for i, method in enumerate(MODELS):
        for version, offsets in PAIR_OFFSETS.items():
            p = pulls.xs((method, version), level=("method", "version")).loc[COEFFICIENTS]
            # Style the whiskers separately so the markers stay unconnected.
            _, _, bars = ax.errorbar(x+offsets[i], p["mean"], yerr=p.width, ls="none",
                                     elinewidth=style["error_lw"], capsize=style["cap_pt"],
                                     **marker(method, style["marker_pt"][i], version))
            bars[0].set_linestyle(spec["whiskers"][version])


def coverage_summary(frame, coverage):
    spec, style = LAYOUT["coverage"], LAYOUT["measurements"]
    center = coverage.median_pct.unique().item()
    limits = center + np.array([-1, 1])*spec["half_range"]
    ax, x = strip(frame, "c", dict(spec, ylim=limits))
    ax.axhspan(coverage.low_pct.unique().item(), coverage.high_pct.unique().item(),
               color=spec["shade"], lw=0, zorder=-1)
    check_bounds(coverage.coverage_pct, 0, limits)
    table = coverage.set_index(["method", "version", "poi"]).coverage_pct.sort_index()
    for i, method in enumerate(MODELS):
        for version, offsets in PAIR_OFFSETS.items():
            values = table.loc[(method, version)].loc[COEFFICIENTS]
            ax.plot(x+offsets[i], values, ls="none", **marker(method, style["marker_pt"][i], version))


def precision(frame, gain):
    spec, style = LAYOUT["precision"], LAYOUT["measurements"]
    ax, x = strip(frame, "d", spec)
    check_bounds(gain.reduction_calibrated, gain.se, spec["ylim"])
    check_bounds(gain.reduction_raw, 0, spec["ylim"])
    ax.plot(x, gain.reduction_raw, **spec["uncalibrated"])
    point = marker(COMBINED, style["marker_pt"][1], color=spec["calibrated"]["color"])
    ax.errorbar(x, gain.reduction_calibrated, yerr=gain.se, elinewidth=style["error_lw"],
                capsize=style["cap_pt"], **{**point, **spec["calibrated"]})


def render(out, bias, pulls, coverage, gain):
    heights = LAYOUT["heights"]
    width = LAYOUT["width_mm"]*MM
    fig = plt.figure(figsize=(width, sum(heights.values())/72))
    gs = fig.add_gridspec(len(heights), 1, left=0, right=1, top=1, bottom=0, hspace=0,
                          height_ratios=list(heights.values()))
    frames = {}
    for i, (key, height) in enumerate(heights.items()):
        frame = frames[key] = fig.add_subplot(gs[i])
        frame.set_axis_off()
        frame.set(xlim=(0, width*72), ylim=(0, height))
        if key != "legend":
            frame.text(1.5, height-2.7, f"({key})", weight="bold", fontsize=PRINT["letter_pt"], va="top")
    legend(frames["legend"])
    response(frames["a"], bias)
    pull_summary(frames["b"], pulls)
    coverage_summary(frames["c"], coverage)
    precision(frames["d"], gain)
    savefig(fig, out, STEM, ("pdf", "png"))
    for key, frame in frames.items():
        for other in frames.values():
            other.set_visible(other is frame)
        bounds = frame.get_position().transformed(fig.transFigure).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(out / f"{STEM}_{key}.pdf", bbox_inches=bounds)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=repo_path("output/figure4"))
    out = parser.parse_args().output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    bias, pulls, coverage, gain = load()
    with BASE_STYLE.context(), plt.rc_context(STYLE["typography"]):
        render(out, bias, pulls, coverage, gain)
    bias.to_csv(out / "calibrated-response.csv", index=False)
    pulls.xs("calibrated", level="version").to_csv(out / "calibrated-pulls.csv")
    whiskers = pulls[["mean", "width"]]
    whiskers.assign(low=pulls["mean"]-pulls.width, high=pulls["mean"]+pulls.width).to_csv(out / "pull-whiskers.csv")
    coverage.to_csv(out / "coverage.csv", index=False)
    gain.to_csv(out / "precision.csv")
    for source in repo_path("manuscript/figure4").glob(f"{STEM}_*.tex"):
        if source.parent != out:
            copyfile(source, out / source.name)


if __name__ == "__main__":
    main()
