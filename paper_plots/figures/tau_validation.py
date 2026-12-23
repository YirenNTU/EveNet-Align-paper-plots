"""Pull and linearity tests of the tau spin measurement, before and after the linear calibration."""
from __future__ import annotations

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from figures.common import repo_path, savefig, sha256, write_outputs
from styles.style import TAU_B, TAU_C

NAMES = TAU_B + TAU_C
VERSIONS = ("uncalibrated", "calibrated")
GREY = "#999999"
BINS = [f"bin{i}" for i in range(32)]
RC = {
    "font.size": 7.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8.5,
    "axes.linewidth": .8, "axes.spines.top": True, "axes.spines.right": True,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.7, "ytick.minor.size": 1.7,
    "xtick.major.width": .8, "ytick.major.width": .8, "xtick.minor.width": .6, "ytick.minor.width": .6,
}


def label(k):
    return rf"$B^{{{k[2]}}}_{{{k[3]}}}$" if k[0] == "B" else rf"$C_{{{k[2:]}}}$"


def number(x, _=None):
    return f"{x:g}".replace("-", "−")


def line(x, y, se):
    """Straight line weighted by 1/se^2: offset, slope."""
    slope, offset = np.polyfit(x, y, 1, w=1 / np.asarray(se))
    return offset, slope


def load(cfg):
    """Read the frozen tables and re-derive the calibration, the calibrated points and the reductions."""
    root = repo_path(cfg["data"])
    meta = json.loads((root / "provenance.json").read_text())
    for name, digest in meta["table_sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Unexpected table digest for {name}")
    read = lambda name: pd.read_csv(root / name, float_precision="round_trip")
    points, pulls = read("linearity-points.csv"), read("pulls.csv").set_index(["version", "method", "poi"]).sort_index()
    hist = read("pull-histograms.csv").set_index(["version", "method", "poi"])
    gain, cal = read("precision.csv").set_index("poi").loc[NAMES], read("calibration.csv").set_index(["poi", "method"])

    test, lines = [], {}
    for (k, m), g in points.groupby(["poi", "method"]):
        c, t = g[g.role == "calibration"], g[g.role == "test"].sort_values("true_shift")
        offset, slope = line(c.true_shift, c.expected_shift, c.toy_se)
        np.testing.assert_allclose([offset, slope], cal.loc[(k, m), ["offset", "slope"]], rtol=0, atol=1e-6)
        for version, a, b in (("uncalibrated", 0, 1), ("calibrated", *cal.loc[(k, m), ["offset", "slope"]])):
            d = pd.DataFrame(dict(version=version, poi=k, method=m, requested_shift=t.requested_shift, true_shift=t.true_shift,
                                  fitted_shift=(t.toy_shift - a) / b, se=t.toy_se / b))
            test.append(d)
            lines[version, k, m] = line(d.true_shift, d.fitted_shift, d.se)
    slope = cal.slope.unstack()
    np.testing.assert_allclose(gain.reduction_raw, 100 * (1 - gain.sd_dgpo / gain.sd_evenet), atol=1e-8)
    np.testing.assert_allclose(gain.reduction_calibrated, 100 * (
        1 - gain.sd_dgpo / slope.DGPO7500[NAMES] / (gain.sd_evenet / slope.EveNet287[NAMES])), atol=1e-8)
    if not (hist[["below", "above", *BINS]].sum(axis=1) == meta["nominal_toys"]).all():
        raise ValueError("Pull histograms do not contain all nominal pseudo-experiments")
    np.testing.assert_allclose(hist.loc[pulls.index, ["mean", "width"]], pulls[["mean", "width"]], atol=1e-10)
    return pd.concat(test, ignore_index=True), lines, pulls, hist, gain, meta


def markers(cfg, x, y, m, ax, **kw):
    _, color, mk = cfg["models"][m]
    ax.errorbar(x, y, fmt=mk, color=color, ms=3.6 if mk == "o" else 2.7, mfc="white" if mk == "o" else color,
                mew=.9, elinewidth=.9, **kw)


def handle(color, mk, **kw):
    return Line2D([], [], color=color, marker=mk, mew=.9, mfc="white" if mk == "o" else color, **kw)


def pull_figure(cfg, pulls, hist, gain, meta):
    """(a) before and (b) after calibration: pulls, means, widths. (c) reduction of the calibrated spread."""
    models = cfg["models"]
    fig = plt.figure(figsize=(cfg["width_in"], cfg["pull_height_in"]))
    base = {k: 14 - i for i, k in enumerate(NAMES)}
    rows = np.array(list(base.values())) + .4
    x = np.linspace(-4, 4, 401)
    edges, scale = np.linspace(-4, 4, 33), 1.75
    box = dict(bottom=.108, top=.905)
    grids = [fig.add_gridspec(1, 3, left=lo, right=hi, width_ratios=[1.75, 1, 1], wspace=.09, **box)
             for lo, hi in ((.052, .435), (.459, .842))]
    axes = [fig.add_subplot(g) for grid in grids for g in grid]
    axes.append(fig.add_subplot(fig.add_gridspec(1, 1, left=.866, right=.99, **box)[0]))
    for n, version in enumerate(VERSIONS):
        ax, mean, width = axes[3 * n:3 * n + 3]
        for k, z in base.items():
            for m, (_, color, _) in models.items():
                density = scale * hist.loc[(version, m, k), BINS].to_numpy(float) / (meta["nominal_toys"] * .25)
                ax.stairs(density + z, edges, baseline=z, fill=True, color=color, alpha=.16, lw=0)
                ax.stairs(density + z, edges, baseline=None, color=color, lw=.9)
            ax.plot(x, scale * np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi) + z, color="black", ls="--", lw=.8)
        ax.set(xlim=(-4, 4), xticks=[-2, 0, 2], xlabel="Pull")
        ax.xaxis.set_minor_locator(MultipleLocator(.5))
        for ax, key, centre, half, ticks, minor in ((mean, "mean", 0, .66, [-.4, 0, .4], .1),
                                                    (width, "width", 1, .14, [.9, 1, 1.1], .02)):
            ax.axvline(centre, color=GREY, ls="--", lw=.9)
            for m, dy in zip(models, (.13, -.13)):
                s = pulls.loc[(version, m)].loc[NAMES]
                assert ((s[key] - centre).abs() + s[f"{key}_se"]).max() < half, key
                markers(cfg, s[key], rows + dy, m, ax, xerr=s[f"{key}_se"])
            ax.set(xlim=(centre - half, centre + half), xticks=ticks, xlabel=f"Pull {key}")
            ax.xaxis.set_minor_locator(MultipleLocator(minor))
    ax = axes[-1]
    ax.axvline(0, color=GREY, ls="--", lw=.9)
    markers(cfg, gain.reduction_calibrated, rows, "DGPO7500", ax, xerr=gain.se)
    assert (gain.reduction_calibrated - gain.se).min() > -2 and (gain.reduction_calibrated + gain.se).max() < 7.5
    ax.set(xlim=(-2, 7.5), xticks=[0, 3, 6], xlabel="Uncertainty\nreduction [%]")
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    for i, ax in enumerate(axes):
        ax.set_ylim(-.12, 15)
        for z in (9, 12):
            ax.axhline(z - .06, color="black", lw=.6)
        ax.set_yticks(rows, [label(k) for k in NAMES] if i == 0 else [])
        ax.tick_params(axis="y", length=0, labelsize=8.5)
        ax.xaxis.set_major_formatter(number)
        if i in (0, 3, 6):
            ax.text(0, 1.012, f"({'abc'[i // 3]})", transform=ax.transAxes, fontsize=9, weight="bold", va="bottom")
    handles = [(Patch(facecolor=mpl.colors.to_rgba(c, .25), edgecolor=c), handle(c, mk, ls="none", ms=3.9 if mk == "o" else 3.1))
               for _, c, mk in models.values()] + [Line2D([], [], color="black", ls="--", lw=.8)]
    fig.legend(handles, [v[0] for v in models.values()] + ["Standard normal"], loc="upper center", ncol=3,
               bbox_to_anchor=(.52, 1.005), columnspacing=2)
    return fig


def linearity_figure(cfg, points, lines):
    """(a) before and (b) after calibration: fitted against true shift, with the bias below."""
    models, height = cfg["models"], cfg["linearity_height_in"]
    fig = plt.figure(figsize=(cfg["width_in"], height))
    head, foot, gap = .27 / height, .4 / height, .3 / height
    step = (1 - head - foot + gap) / 2
    # rows n, r, k; columns B^A, B^B and the spin-correlation matrix
    grid = [[f"B_A{i}", f"B_B{i}"] + [f"C_{i}{j}" for j in "nrk"] for i in "nrk"]
    for n, version in enumerate(VERSIONS):
        edge = 1 - head - n * step
        outer = fig.add_gridspec(3, 5, left=.104, right=.992, bottom=edge - step + gap, top=edge, hspace=.09, wspace=.07)
        fig.text(.004, edge + .04 / height, f"({'ab'[n]})", fontsize=9, weight="bold", va="bottom")
        for r, row in enumerate(grid):
            for c, k in enumerate(row):
                cell = outer[r, c].subgridspec(2, 1, height_ratios=[1.7, 1], hspace=0)
                top, low = fig.add_subplot(cell[0]), fig.add_subplot(cell[1])
                top.plot([-5, 5], [-5, 5], color=GREY, ls="--", lw=.9)
                low.axhline(0, color=GREY, ls="--", lw=.9)
                for m, (_, color, mk) in models.items():
                    p = points[(points.version == version) & (points.poi == k) & (points.method == m)]
                    a, b = lines[version, k, m]
                    x = np.array([p.true_shift.min(), p.true_shift.max()])
                    for ax, minus, lim in ((top, 0, 4.6), (low, 1, .55)):
                        value = p.fitted_shift - minus * p.true_shift
                        assert (value.abs() + p.se).max() < lim, (k, m)
                        ax.plot(x, a + (b - minus) * x, color=color, lw=1.1)
                        markers(cfg, p.true_shift, value, m, ax, yerr=p.se, zorder=3 if mk == "o" else 4)
                top.text(.07, .9, label(k), transform=top.transAxes, fontsize=8.5, va="top")
                top.set(ylim=(-4.6, 4.6), yticks=[-3, 0, 3])
                low.set(ylim=(-.55, .55), yticks=[-.3, 0, .3])
                top.yaxis.set_minor_locator(MultipleLocator(1))
                low.yaxis.set_minor_locator(MultipleLocator(.1))
                for ax, text in ((top, "Fitted shift"), (low, "Bias")):
                    ax.set(xlim=(-4.2, 4.2), xticks=[-3, 0, 3])
                    ax.xaxis.set_minor_locator(MultipleLocator(1))
                    ax.xaxis.set_major_formatter(number)
                    ax.yaxis.set_major_formatter(number)
                    ax.tick_params(labelleft=c == 0, labelbottom=ax is low and r == 2 and n == 1)
                    if c == 0:
                        ax.set_ylabel(text + "\n" + r"[$\sigma_{\mathrm{ref}}$]", linespacing=1.1)
                        ax.yaxis.set_label_coords(-.31, .5)
    fig.supxlabel(r"True shift [$\sigma_{\mathrm{ref}}$]", x=.548, y=.06 / height, fontsize=8.5)
    handles = [handle(c, mk, ms=4.2 if mk == "o" else 3.4, lw=1.1, label=name) for name, c, mk in models.values()]
    handles.append(Line2D([], [], color=GREY, ls="--", lw=.9, label="Ideal response"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(.548, 1.003), columnspacing=2)
    return fig


def make(cfg, style, out_root, formats):
    points, lines, pulls, hist, gain, meta = load(cfg)
    out, written = out_root / cfg["out"], []
    with style.context(), plt.rc_context(RC):
        for stem, fig in ((cfg["pull_stem"], pull_figure(cfg, pulls, hist, gain, meta)),
                          (cfg["linearity_stem"], linearity_figure(cfg, points, lines))):
            written += savefig(fig, out, stem, formats)
            plt.close(fig)
    caption = f"""\
Pulls. {meta['nominal_toys']:,} pseudo-experiments at the nominal spin coefficients, drawn from {meta['held_out_events']:,} held-out events that enter neither the response matrices nor the fit templates. (a) Before and (b) after the linear calibration of each coefficient and model: pull distributions, means and widths. The pull divides the fitted minus the true value by the likelihood-interval uncertainty on the side of the true value. (c) Reduction in the standard deviation of the calibrated estimates with DGPO relative to EveNet f.t., on average {gain.reduction_calibrated.mean():.1f}% ({gain.reduction_raw.mean():.1f}% before calibration). Error bars show one standard deviation. Those on the pull means in (a) and on (c) include the pseudo-experiments and the held-out simulated events, the others only the pseudo-experiments. Response matrices and fit templates are held fixed.

Linearity. Mean fitted shift and bias against the true shift, (a) before and (b) after the calibration, in units of the EveNet f.t. Asimov uncertainty. Requested shifts are 0, ±1.5 and ±3. Points show the achieved shifts, and C_kk can only be lowered. The calibration uses fits without statistical fluctuations at requested shifts of 0, ±1 and ±2. Solid lines are fits to the points shown, dashed lines the ideal response. Error bars show the statistical uncertainty of the pseudo-experiments, {meta['nominal_toys']:,} at zero shift and {meta['shifted_toys']} at each other point. The calibration and this test share the same simulated events."""
    write_outputs(out, tables={"linearity-source-table.csv": points, "pull-source-table.csv": pulls.reset_index(),
                               "precision-source-table.csv": gain.reset_index()},
                  caption=caption, provenance={**meta, "config": cfg})
    return written
