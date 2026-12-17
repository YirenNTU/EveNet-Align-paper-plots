"""Compose the ttbar measurements from the native evaluation files and Table V."""
import argparse
from pathlib import Path
from shutil import copyfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import LogLocator, MultipleLocator, NullFormatter

from config import BASE_STYLE
from figure3_config import BINS, LAYOUT, RUNS, STYLE
from figures.common import figsize, repo_path, signed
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


def plot_area(frame, code):
    width, height = frame.get_position().size * frame.figure.get_size_inches() * 72
    left, bottom, right, top = LAYOUT["plot_margin_pt"][code]
    return frame.inset_axes([left/width, bottom/height, 1-(left+right)/width, 1-(bottom+top)/height])


def letter(frame, code):
    frame.annotate(f"({code})", (0, 1), xycoords="axes fraction", xytext=(1.5, -1.5),
                   textcoords="offset points", ha="left", va="top", weight="bold",
                   fontsize=LAYOUT["letter_pt"])


def trajectory(frame, points):
    ax = plot_area(frame, "a")
    ax.set(xscale="log", xlim=LAYOUT["xlim"], ylim=LAYOUT["ylim"],
           xlabel=r"$W_1(p_T^\nu)\,/\,W_1^{\mathrm{diff}}(p_T^\nu)$",
           ylabel=r"$\mathrm{median}_i\,(\sigma_i/\sigma_i^{\mathrm{diff}})$ for $p_T^{t_1}$")
    ax.set_xticks(LAYOUT["x_ticks"], [f"{x:g}" for x in LAYOUT["x_ticks"]])
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    ax.yaxis.set_minor_locator(MultipleLocator(0.005))
    guide = dict(color="0.65", ls=(0, (4, 3)), lw=0.65, zorder=0)
    ax.axvline(1, **guide)
    ax.axhline(1, **guide)
    for col, limits in (("w1_ratio", "xlim"), ("sigma_ratio", "ylim")):
        assert points[col].between(*LAYOUT[limits], inclusive="neither").all()
    for model, group in points.groupby("model", sort=False):
        p = group[group.common].sort_values("step")
        color = STYLE["colors"][model]
        marker, size = STYLE["markers"][model]
        x, y = p.w1_ratio.to_numpy(), p.sigma_ratio.to_numpy()
        ax.plot(x, y, color=color, lw=0.95, marker="o", ms=2.75, mfc="white", mew=0.8,
                markevery=slice(1, None))
        # Place an arrow on the first measured segment in log-space display coordinates.
        frac = np.array([0.38, 0.62])
        xx, yy = x[0]*(x[1]/x[0])**frac, y[0]+(y[1]-y[0])*frac
        ax.annotate("", (xx[1], yy[1]), (xx[0], yy[0]),
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=7.3, lw=0.8, color=color,
                                    shrinkA=0, shrinkB=0))
        r = group.loc[group.reported].iloc[0]
        ax.plot(r.w1_ratio, r.sigma_ratio, marker=marker, ms=size+0.8, mec="white", mew=0.5,
                mfc=color, ls="", zorder=5)
        dx, dy, align = LAYOUT["step_labels"][model]
        ax.annotate(f"{r.step:,}", (r.w1_ratio, r.sigma_ratio), xytext=(dx, dy),
                    textcoords="offset points", ha=align, va="center", fontsize=7.3)
    shape, size = STYLE["markers"]["pretrained"]
    ax.plot(1, 1, marker=shape, ms=size+0.6, color=STYLE["colors"]["pretrained"],
            mec="white", mew=0.5, zorder=5)


def mass_color(i):
    base = np.array(to_rgb(STYLE["colors"]["hybrid"]))
    blend = LAYOUT["mass_shades"][i]
    return (1 - abs(blend)) * base + max(blend, 0)


def differential(frame, bins, flat):
    ax = plot_area(frame, "b")
    lo, hi = LAYOUT["gain_limits"]
    assert lo < bins.gain.min() and bins.gain.max() < hi
    xlabel, bins_x = BINS["xlabels"]["pt_t1"]
    ax.set(ylim=LAYOUT["gain_limits"], xlabel=xlabel, ylabel="Uncertainty reduction [%]")
    ax.axhline(0, color="0.55", lw=0.65, ls=(0, (4, 3)), zorder=0)
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_minor_locator(MultipleLocator(0.5))
    ax.tick_params(axis="x", top=False)
    masses = LAYOUT["mass_labels"]
    n = len(bins_x)
    offsets = np.linspace(-0.24, 0.24, len(masses))
    for i, label in enumerate(masses):
        t = bins[bins.mtt_bin == i].sort_values("observable_bin")
        color = mass_color(i)
        if flat:
            x = t.bin + 0.5
            ax.text((i+0.5)*n, 7.33, label, ha="center", va="center", fontsize=7.4)
        else:
            x = t.observable_bin + 0.5 + offsets[i]
        ax.plot(x, t.gain, marker=LAYOUT["mass_markers"][i], ms=4.2,
                color=color, mec=color, mew=0.6, lw=0.82, ls="-" if flat else "none", label=label)
        if i:
            ax.axvline(i*n if flat else i, ymax=0.88 if flat else 0.80, color="0.8", lw=0.5, zorder=0)
    if flat:
        ax.set_xlim(0, n * len(masses))
        ax.text(0.5, 0.94, r"$m_{t\bar t}$ [GeV]", transform=ax.transAxes, ha="center", va="center", fontsize=8)
        ticks = [n*i+j for i in range(len(masses)) for j in range(1, n)]
        ax.set_xticks(ticks, [label.split("–")[0].lstrip("≥") for label in bins_x[1:]]*len(masses))
        ax.tick_params(axis="x", labelsize=6.9)
    else:
        ax.set_xlim(0, n)
        ax.set_xticks(np.arange(n)+0.5, bins_x)
        ax.tick_params(axis="x", length=0)
        ax.set_xticks(np.arange(n+1), minor=True)
        ax.tick_params(axis="x", which="minor", bottom=True, top=False, length=3)
        ax.legend(ncols=len(masses), loc="upper center", title=r"$m_{t\bar t}$ [GeV]",
                  handlelength=1, handletextpad=0.35, columnspacing=1.4,
                  borderaxespad=0.25, labelspacing=0.3, fontsize=7.5, title_fontsize=8)


def text_color(rgb):
    """Choose black or white by the larger luminance contrast ratio."""
    x = np.asarray(rgb[:3])
    linear = np.where(x <= 0.04045, x/12.92, ((x+0.055)/1.055)**2.4)
    lum = linear @ [0.2126, 0.7152, 0.0722]
    return "black" if (lum+0.05)**2 >= 1.05*0.05 else "white"


def comparison(ax, table):
    spec = LAYOUT["heatmap"]
    width, height = ax.get_position().size * ax.figure.get_size_inches() * 72
    ax.set(xlim=(0, width), ylim=(height, 0))
    cmap = LinearSegmentedColormap.from_list("ttbar", spec["colors"], N=257)
    left, gap = spec["left_pt"], spec["group_gap_pt"]
    top, pad = spec["top_pt"], spec["pair_gap_pt"]
    group_w = (width - left - spec["right_pt"] - gap)/2
    cw = group_w / 5
    ch = (height - top - spec["bottom_pt"] - (len(RUNS)-1)*pad)/len(table)
    inset = spec["cell_gap_pt"]/2
    for j, info in enumerate(RUNS):
        y = top + j*(2*ch+pad)
        ax.text(left-38, y+ch, info, ha="right", va="center", fontsize=8)
        if j:
            ax.hlines(y-pad/2, 4.5, width-spec["right_pt"], color="0.76", lw=0.42)
        for r, method in enumerate(table.loc[info].index):
            ax.text(left-5, y+(r+0.5)*ch, method, ha="right", va="center")
    for g, (title, cap, ticks) in enumerate(zip(spec["headings"], spec["limits"], spec["ticks"])):
        x0 = left + g*(group_w + gap)
        norm = Normalize(-cap, cap, clip=True)
        ax.text(x0+group_w/2, 8, title, ha="center", va="center", fontsize=8.5)
        for j in range(5):
            x = x0 + j*cw
            col = g*5 + j
            ax.text(x+cw/2, top-9, spec["labels"][col], ha="center", va="center", fontsize=8)
            for i, value in enumerate(table.iloc[:, col]):
                y = top + i*ch + (i//2)*pad
                color = cmap(norm(value))
                ax.add_patch(Rectangle((x+inset, y+inset), cw-2*inset, ch-2*inset,
                                       facecolor=color, edgecolor="none"))
                ax.text(x+cw/2, y+ch/2, signed(value, 1), color=text_color(color),
                        ha="center", va="center", fontsize=7.6)
        bar = ax.inset_axes([(x0+0.105*group_w)/width, 15.5/height, 0.79*group_w/width, 5.0/height])
        cb = ax.figure.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=bar,
                                orientation="horizontal", extend="both", extendfrac=0.035)
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor("face")
        cb.solids.set_linewidth(0.52)
        cb.outline.set_linewidth(0.35)
        cb.outline.set_edgecolor("0.6")
        labels = [(f"{v:+g}" if v else "0").replace("-", "−") for v in ticks]
        labels[0], labels[-1] = "≤"+labels[0], "≥"+labels[-1]
        cb.set_ticks(ticks, labels=labels)
        cb.ax.tick_params(which="both", top=False, bottom=True, direction="out", length=1.8,
                          width=0.45, pad=1.8, labelsize=7)


def render(out, table, points, bins, flat):
    fig = plt.figure(figsize=figsize(LAYOUT["width_mm"], LAYOUT["height_mm"]))
    gs = GridSpec(3, 2, figure=fig, left=0, right=1, top=1, bottom=0, hspace=0,
                  height_ratios=LAYOUT["row_heights"], width_ratios=LAYOUT["top_widths"],
                  wspace=LAYOUT["top_gap"])
    frames = {k: fig.add_subplot(s) for k, s in
              (("legend", gs[0, :]), ("a", gs[1, 0]), ("b", gs[1, 1]), ("c", gs[2, :]))}
    for name, ax in frames.items():
        ax.set_axis_off()
        if name != "legend":
            letter(ax, name)
    legend(frames["legend"])
    trajectory(frames["a"], points)
    differential(frames["b"], bins, flat)
    comparison(frames["c"], table)
    name = STEM + ("_flat" if flat else "")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    for key, ax in frames.items():
        if flat and key != "b":
            continue
        for other in frames.values():
            other.set_visible(other is ax)
        bbox = ax.get_position().transformed(fig.transFigure).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(out / f"{STEM}_{key}{'_flat' if flat else ''}.pdf", bbox_inches=bbox)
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
    with BASE_STYLE.context(), plt.rc_context(STYLE["typography"]):
        render(out, table, points, bins, False)
        render(out, table, points, bins, True)


if __name__ == "__main__":
    main()
