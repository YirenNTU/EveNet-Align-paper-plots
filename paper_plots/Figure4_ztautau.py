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
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import offset_copy

from config import BASE_STYLE
from figure4_config import BASELINE, COEFFICIENTS, COMBINED, GRID, GROUP, LAYOUT, MODELS, PRINT, STYLE
from figures.common import repo_path, savefig
from figures.tau_validation import number
from figures.ztautau_figure4_data import load
from styles.style import MM, TAU_B, tau_label

STEM = "Figure4_ztautau"
DGPO_COLOR = MODELS[COMBINED][1]


def marker(method, size):
    _, color, shape = MODELS[method]
    return dict(marker=shape, ms=size, color=color, mfc="white" if method == BASELINE else color,
                mew=0.85 if method == BASELINE else 0.6)


def legend(frame):
    handles = [Line2D([], [], **marker(method, size), lw=1, label=MODELS[method][0])
               for method, size in zip(MODELS, LAYOUT["measurements"]["marker_pt"])]
    handles.append(Line2D([], [], label="Ideal response", **LAYOUT["guide"]))
    for key in ("uncalibrated", "calibrated"):
        handles.append(Line2D([], [], color=DGPO_COLOR, label=key.capitalize()+" (c)",
                              **LAYOUT["precision"][key]))
    frame.legend(handles=handles, loc="center", ncols=len(handles), fontsize=PRINT["legend_pt"],
                 **{**STYLE["legend_style"], "handlelength": 1.95, "columnspacing": 1.25})


def check_bounds(values, errors, bounds):
    if not ((values-errors > bounds[0]) & (values+errors < bounds[1])).all():
        raise ValueError(f"Measurement or error bar outside {bounds}")


def axes(frame, bounds, spec, label, size=None):
    ax = frame.inset_axes(bounds, transform=frame.transData)
    ax.set(yticks=spec["ticks"], ylim=spec["ylim"])
    ax.yaxis.set_minor_locator(MultipleLocator(spec["minor"]))
    ax.yaxis.set_major_formatter(number)
    ax.tick_params(labelleft=bool(label))
    if label:
        frame.text(LAYOUT["ylabel_x"], bounds[1]+bounds[3]/2, label, rotation=90, ha="center",
                   va="center", linespacing=1.05, fontsize=size or STYLE["typography"]["axes.labelsize"])
    return ax


def draw_points(ax, p, method, key, grid, i):
    # The two vertical strokes meet at the actual shift. Half-caps keep paired
    # errors distinguishable without displacing either marker or the fit.
    x = p.true_shift.to_numpy()
    extent = np.array([x.min(), x.max()])
    line = p.fit_intercept.iloc[0] + p.fit_slope.iloc[0] * extent
    if key == "fitted_shift":
        line += extent
    ax.plot(extent, line, color=MODELS[method][1], lw=grid["fit_lw"], solid_capstyle="butt")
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
    dx, dy = grid["gap"]
    w = (width-left-LAYOUT["right"]+dx)/len(GRID[0]) - dx
    h = (height-bottom-grid["top"]+dy)/len(GRID) - dy
    low = grid["bias_fraction"]*h
    check_bounds(bias.true_shift, 0, grid["xlim"])
    for key in ("fitted_shift", "bias"):
        check_bounds(bias[key], bias.se, grid[key]["ylim"])
    groups = bias.groupby(["poi", "method"])
    for row, names in enumerate(GRID):
        y = bottom+(len(GRID)-1-row)*(h+dy)
        for col, poi in enumerate(names):
            x = left+col*(w+dx)
            for key, base, size in (("fitted_shift", y+low, h-low), ("bias", y, low)):
                spec = grid[key]
                label = spec["label"]+"\n"+r"[$\sigma_{\mathrm{ref}}$]" if col == 0 else ""
                ax = axes(frame, (x, base, w, size), spec, label, grid["label_pt"])
                ax.set(xticks=grid["xticks"], xlim=grid["xlim"])
                ax.xaxis.set_minor_locator(MultipleLocator(grid["xminor"]))
                ax.tick_params(labelbottom=key == "bias" and row == len(GRID)-1, length=2.5)
                if key == "fitted_shift":
                    ax.spines["bottom"].set_visible(False)
                    ax.plot(grid["xlim"], grid["xlim"], **LAYOUT["guide"])
                    ax.text(0.065, 0.9, tau_label(poi), transform=ax.transAxes, va="top",
                            fontsize=LAYOUT["coefficient_pt"])
                else:
                    ax.axhline(0, **LAYOUT["guide"])
                for i, method in enumerate(MODELS):
                    draw_points(ax, groups.get_group((poi, method)), method, key, grid, i)
    frame.text((left+width-LAYOUT["right"])/2, 8.5, r"True shift [$\sigma_{\mathrm{ref}}$]",
               ha="center", va="center", fontsize=STYLE["typography"]["axes.labelsize"])


def strip(frame, base, height, spec, labels=False):
    left = LAYOUT["left"]
    width = frame.get_xlim()[1]-left-LAYOUT["right"]
    ax = axes(frame, (left, base, width, height), spec, spec["label"])
    x = np.arange(len(COEFFICIENTS))
    ax.set_xlim(-0.5, len(x)-0.5)
    ax.set_xticks(x, [tau_label(k) for k in COEFFICIENTS])
    ax.tick_params(axis="x", length=0, labelbottom=labels, labelsize=LAYOUT["coefficient_pt"])
    for boundary in range(GROUP, len(x), GROUP):
        rule = LAYOUT["separator"]
        if boundary == len(TAU_B):
            rule = {**rule, **LAYOUT["polarization_boundary"]}
        ax.axvline(boundary-0.5, **rule)
    ax.axhline(spec["ref"], **LAYOUT["guide"])
    return ax, x


def diagnostics(frame, pulls, coverage):
    cfg, style = LAYOUT["checks"], LAYOUT["measurements"]
    rows = [(pulls, "mean", "mean_se"), (pulls, "width", "width_se"), (coverage, "coverage_pct", "se_pct")]
    h = (frame.get_ylim()[1]-cfg["top"]-cfg["bottom"])/len(rows)
    for j, (data, key, error) in enumerate(reversed(rows)):
        ax, x = strip(frame, cfg["bottom"]+j*h, h, cfg[key])
        if j:
            ax.spines["bottom"].set_visible(False)
        if key == "width":
            ax.yaxis.set_major_formatter("{x:.2f}")
        check_bounds(data[key], data[error], cfg[key]["ylim"])
        for i, method in enumerate(MODELS):
            p = data.loc[data.method == method].set_index("poi").loc[COEFFICIENTS]
            ax.errorbar(x+(2*i-1)*cfg["offset"], p[key], yerr=p[error], ls="none",
                        elinewidth=style["error_lw"], capsize=style["cap_pt"],
                        **marker(method, style["marker_pt"][i]))


def precision(frame, gain):
    spec, style = LAYOUT["precision"], LAYOUT["measurements"]
    height = frame.get_ylim()[1]-spec["bottom"]-spec["top"]
    ax, x = strip(frame, spec["bottom"], height, spec, labels=True)
    check_bounds(gain.reduction_calibrated, gain.se, spec["ylim"])
    check_bounds(gain.reduction_raw, 0, spec["ylim"])
    ax.plot(x, gain.reduction_raw, color=DGPO_COLOR, **spec["uncalibrated"])
    ax.errorbar(x, gain.reduction_calibrated, yerr=gain.se, elinewidth=style["error_lw"],
                capsize=style["cap_pt"], **marker(COMBINED, style["marker_pt"][1]), **spec["calibrated"])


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
    diagnostics(frames["b"], pulls, coverage)
    precision(frames["c"], gain)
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
    pulls.to_csv(out / "calibrated-pulls.csv", index=False)
    coverage.to_csv(out / "coverage.csv", index=False)
    gain.to_csv(out / "precision.csv")
    for source in repo_path("manuscript/figure4").glob(f"{STEM}_*.tex"):
        if source.parent != out:
            copyfile(source, out / source.name)


if __name__ == "__main__":
    main()
