"""Spin response, coverage and precision in simulated Z to tau pairs, with a pull appendix."""
import argparse
from pathlib import Path
from shutil import copyfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.container import ErrorbarContainer
from matplotlib.legend_handler import HandlerErrorbar, HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MultipleLocator

from config import BASE_STYLE
from figure4_config import (BASELINE, COEFFICIENTS, COMBINED, GRID, GROUP, LAYOUT,
                            MODELS, PAIR_OFFSETS, PRINT, STYLE)
from figures.common import repo_path, savefig
from figures.tau_validation import number
from figures.ztautau_figure4_data import load
from styles.result_plot import soften
from styles.style import MM, TAU_B, tau_label

STEM = "Figure4_ztautau"
APPENDIX = "Figure4_pull_appendix"


def marker(method, size, version=None, color=None):
    _, model_color, shape = MODELS[method]
    color = color or model_color
    filled = method == COMBINED if version is None else version == "calibrated"
    face = color if filled else ("none" if version is None else "white")
    return dict(marker=shape, ms=size, color=color, mfc=face,
                mew=0.85 if method == BASELINE else 0.6)


def legend(frame, appendix=False):
    spec = LAYOUT["legend"]
    style = {**STYLE["legend_style"], "loc": "center", "fontsize": PRINT["legend_pt"]}
    models = [Line2D([], [], **marker(method, size, "calibrated"), lw=1, ls="none" if appendix else "-",
                     label=MODELS[method][0])
              for method, size in zip(MODELS, LAYOUT["grid"]["marker_pt"])]
    # Center each row independently of the label widths in the other row.
    style["handlelength"] = spec["appendix_length"] if appendix else spec["model_length"]
    frame.add_artist(frame.legend(handles=models, ncols=len(models),
                                  bbox_to_anchor=(0.5, spec["models_y"]), **style))
    handles, labels = [], []
    if not appendix:
        handles.append(Line2D([], [], **LAYOUT["grid"]["ideal"]))
        labels.append("Ideal response")
    color = LAYOUT["status_legend_color"]
    for key in PAIR_OFFSETS:
        raw = key == "uncalibrated"
        face = "white" if raw else color
        point = dict(color=color, marker="o", ms=4, mfc=face, ls="none", mew=0.85)
        if appendix:
            handle = frame.errorbar([], [], yerr=[], capsize=2, elinewidth=0.8, **point)
            handle[2][0].set_linestyle(LAYOUT["pull"]["whiskers"][key])
            handles.append(handle)
        else:
            handles.append((Line2D([], [], **point),
                            Patch(facecolor=face, edgecolor=color, lw=0.6,
                                  hatch=LAYOUT["precision"]["hatch"] if raw else None)))
        labels.append(key.capitalize())
    style["handlelength"] = spec["appendix_length"] if appendix else spec["guide_length"]
    frame.legend(handles, labels, ncols=len(handles), bbox_to_anchor=(0.5, spec["guides_y"]),
                 handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2),
                              ErrorbarContainer: HandlerErrorbar(yerr_size=0.68)}, **style)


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
    x = p.true_shift.to_numpy()
    extent = np.array([x.min(), x.max()])
    line = p.fit_intercept.iloc[0] + p.fit_slope.iloc[0] * extent
    if key == "fitted_shift":
        line += extent
    fit_color = soften(MODELS[method][1], grid["fit_alpha"])
    ax.plot(extent, line, color=fit_color, lw=grid["fit_lw"], solid_capstyle="butt")
    # Center all models at the achieved shift, including coincident points.
    ax.errorbar(x, p[key], yerr=p.se, ls="none", elinewidth=grid["error_lw"][i],
                capsize=grid["cap_pt"][i], zorder=3+i, **marker(method, grid["marker_pt"][i]))


def response(frame, bias):
    grid = LAYOUT["grid"]
    width, height = frame.get_xlim()[1], frame.get_ylim()[1]
    left, bottom = LAYOUT["left"], grid["bottom"]
    right, top = width-LAYOUT["right"], height-grid["top"]
    nrows, ncols = len(GRID), len(GRID[0])
    w, h = (right-left)/ncols, (top-bottom)/nrows
    low = grid["bias_fraction"]*h
    # Draw each shared edge once across the grid.
    rows = np.linspace(top, bottom, nrows+1)[1:]
    frame.vlines(np.linspace(left, right, ncols+1)[1:-1], bottom, top, **grid["divider"])
    frame.hlines(np.r_[rows[:-1], rows+low], left, right, **grid["divider"])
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
                    ax.text(*grid["coefficient_position"], tau_label(poi), transform=ax.transAxes, va="top",
                            fontsize=LAYOUT["coefficient_pt"])
                else:
                    ax.axhline(0, **{**grid["ideal"], "lw": spec["zero_lw"]})
                for i, method in enumerate(MODELS):
                    draw_points(ax, groups.get_group((poi, method)), method, key, grid, i)
    frame.text((left+right)/2, 8.5, r"True shift [$\sigma_{\mathrm{ref}}$]",
               ha="center", va="center", fontsize=STYLE["typography"]["axes.labelsize"])


def strip_height(key, labels):
    bottom = LAYOUT["label_bottom"] if labels else LAYOUT["strip_bottom"]
    return LAYOUT["strip_top"] + LAYOUT[key]["height"] + bottom


def strip_axes(frame, spec, labels):
    left = LAYOUT["left"]
    width = frame.get_xlim()[1]-left-LAYOUT["right"]
    bottom = LAYOUT["label_bottom"] if labels else LAYOUT["strip_bottom"]
    ax = axes(frame, (left, bottom, width, spec["height"]), spec, spec["label"], {**LAYOUT, **spec})
    ax.yaxis.set_minor_locator(MultipleLocator(spec["minor"]))
    return ax


def strip(frame, spec, labels=False):
    ax = strip_axes(frame, spec, labels)
    x = np.arange(len(COEFFICIENTS))
    ax.set_xlim(-0.5, len(x)-0.5)
    ax.set_xticks(x, [tau_label(k) for k in COEFFICIENTS])
    ax.tick_params(axis="x", length=0, labelbottom=labels, labelsize=LAYOUT["coefficient_pt"])
    for boundary in range(GROUP, len(x), GROUP):
        rule = LAYOUT["separator"]
        if boundary == len(TAU_B):
            rule = {**rule, **LAYOUT["polarization_boundary"]}
        ax.axvline(boundary-0.5, **rule)
    ax.axhline(spec["ref"], **{**LAYOUT["guide"], **spec.get("guide", {})})
    return ax, x


def pull_summary(frame, pulls):
    spec, style = LAYOUT["pull"], LAYOUT["measurements"]
    ax, x = strip(frame, spec, labels=True)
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


def coverage_summary(frame, coverage, labels=False):
    spec, style = LAYOUT["coverage"], LAYOUT["measurements"]
    center = coverage.median_pct.unique().item()
    limits = center + np.array([-1, 1])*spec["half_range"]
    ax, x = strip(frame, dict(spec, ylim=limits), labels)
    ax.axhspan(coverage.low_pct.unique().item(), coverage.high_pct.unique().item(),
               color=spec["shade"], lw=0, zorder=-1)
    check_bounds(coverage.coverage_pct, 0, limits)
    table = coverage.set_index(["method", "version", "poi"]).coverage_pct.sort_index()
    for i, method in enumerate(MODELS):
        for version, offsets in PAIR_OFFSETS.items():
            values = table.loc[(method, version)].loc[COEFFICIENTS]
            ax.plot(x+offsets[i], values, ls="none", **marker(method, style["marker_pt"][i], version))


def overlay(ax, x, table, labels, layout):
    """Use a common baseline and a narrower solid bar so the hatching stays visible."""
    spec = LAYOUT["precision"]
    offsets = np.linspace(-layout["offset"], layout["offset"], len(spec["arms"]))
    for (method, (outline, fill)), dx in zip(spec["arms"].items(), offsets):
        row = table.loc[method].loc[labels]
        check_bounds(row.raw, 0, ax.get_ylim())
        check_bounds(row.adjusted, row.se, ax.get_ylim())
        ax.bar(x+dx, row.raw, layout["width"], facecolor=soften(outline, spec["tint"]),
               edgecolor=outline, hatch=spec["hatch"], lw=spec["outline_lw"])
        ax.bar(x+dx, row.adjusted, layout["width"]*spec["inner_fraction"], color=fill, linewidth=0,
               yerr=row.se, capsize=spec["cap_pt"], ecolor=spec["error_color"],
               error_kw={"elinewidth": spec["error_lw"], "capthick": spec["error_lw"]})


def precision(frame, gain):
    spec = LAYOUT["precision"]
    ax, x = strip(frame, spec, labels=True)
    overlay(ax, x, gain, COEFFICIENTS, spec)


def compare_rewards(frame, table):
    spec = dict(LAYOUT["reward_comparison"], height=LAYOUT["precision"]["height"])
    ax = strip_axes(frame, spec, labels=True)
    x = np.arange(len(spec["groups"]))
    ax.set(xlim=(-0.5, len(x)-0.5), xticks=x, xticklabels=list(spec["groups"].values()))
    ax.tick_params(axis="x", which="both", length=0, labelsize=LAYOUT["coefficient_pt"])
    for edge in x[1:]-0.5:
        ax.axvline(edge, **LAYOUT["separator"])
    overlay(ax, x, table, list(spec["groups"]), spec)


def canvas(heights):
    heights = {"legend": LAYOUT["legend_height"], **heights}
    width = LAYOUT["width_mm"]*MM
    fig = plt.figure(figsize=(width, sum(heights.values())/72))
    gs = fig.add_gridspec(len(heights), 1, left=0, right=1, top=1, bottom=0, hspace=0,
                          height_ratios=list(heights.values()))
    frames = {}
    for i, (key, height) in enumerate(heights.items()):
        frame = frames[key] = fig.add_subplot(gs[i])
        frame.set_axis_off()
        frame.set(xlim=(0, width*72), ylim=(0, height))
    return fig, frames


def render_appendix(out, pulls):
    fig, frames = canvas({"pull": strip_height("pull", labels=True)})
    legend(frames["legend"], appendix=True)
    pull_summary(frames["pull"], pulls)
    savefig(fig, out, APPENDIX, ("pdf", "png"))
    plt.close(fig)


def render(out, bias, coverage, gain, summary=None):
    grouped = summary is not None
    stem = STEM + "_rewards" if grouped else STEM
    heights = {"a": LAYOUT["response_height"], "b": strip_height("coverage", labels=grouped),
               "c": strip_height("precision", labels=True)}
    # Matplotlib anchors PDF hatches at the page top. Pad above the coverage axes
    # so the assembled and standalone precision panels start at the same phase.
    above = LAYOUT["legend_height"] + heights["a"] + heights["b"]
    padding = (-above) % LAYOUT["precision"]["hatch_pitch"]
    fig, frames = canvas({**heights, "b": heights["b"] + padding})
    for key, height in heights.items():
        frames[key].text(1.5, height-2.7, f"({key})", weight="bold", fontsize=PRINT["letter_pt"], va="top")
    legend(frames["legend"])
    response(frames["a"], bias)
    coverage_summary(frames["b"], coverage, labels=grouped)
    if grouped:
        compare_rewards(frames["c"], summary)
    else:
        precision(frames["c"], gain)
    savefig(fig, out, stem, ("pdf", "png"))
    for key, frame in frames.items():
        if grouped and key not in ("b", "c"):
            continue
        for other in frames.values():
            other.set_visible(other is frame)
        bounds = frame.get_position().transformed(fig.transFigure).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(out / f"{stem}_{key}.pdf", bbox_inches=bounds)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=repo_path("output/figure4"))
    out = parser.parse_args().output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    bias, pulls, coverage, gain, summary = load()
    style = {**STYLE["typography"], "hatch.linewidth": LAYOUT["precision"]["hatch_lw"]}
    with BASE_STYLE.context(), plt.rc_context(style):
        render(out, bias, coverage, gain)
        render(out, bias, coverage, gain, summary)
        render_appendix(out, pulls)
    bias.to_csv(out / "calibrated-response.csv", index=False)
    pulls.xs("calibrated", level="version").to_csv(out / "calibrated-pulls.csv")
    whiskers = pulls[["mean", "width"]]
    whiskers.assign(low=pulls["mean"]-pulls.width, high=pulls["mean"]+pulls.width).to_csv(out / "pull-whiskers.csv")
    coverage.to_csv(out / "coverage.csv", index=False)
    gain.rename(columns={"raw": "reduction_raw", "adjusted": "reduction_calibrated"}).to_csv(out / "precision.csv")
    summary.to_csv(out / "reward-summary.csv")
    for source in repo_path("manuscript/figure4").glob("Figure4_*.tex"):
        if source.parent != out:
            copyfile(source, out / source.name)


if __name__ == "__main__":
    main()
