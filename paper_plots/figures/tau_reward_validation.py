"""Compare the three tau reconstruction checkpoints using paired pseudo-experiments."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from figures.tau_validation import NAMES, VERSIONS, label

BASELINE = "EveNet287"


def load_comparison(root, models, summary):
    """Check the calibration and recover the reductions from the measured spreads."""

    def read(filename, index):
        return pd.read_csv(root / filename).set_index(index, verify_integrity=True).sort_index()

    idx = ["version", "method", "poi"]
    stats = read("validation.csv", idx)
    scale = read("calibration.csv", ["method", "poi"])
    sd = read("uncertainty.csv", idx).toy_sd
    gains = read("coefficient-precision.csv", ["reference", "method", "poi"]).loc[BASELINE]
    pts = read("linearity.csv", idx + ["state"])
    raw, after = pts.loc["uncalibrated"], pts.loc["calibrated"]
    pd.testing.assert_index_equal(raw.index, after.index)
    pars = raw.reset_index().join(scale, on=["method", "poi"])
    assert len(stats) == 2 * len(models) * len(NAMES)
    assert (pars.slope > 0).all()
    np.testing.assert_allclose(raw.x, after.x)
    np.testing.assert_allclose((pars.fitted - pars.offset) / pars.slope, after.fitted, atol=1e-10)
    np.testing.assert_allclose(pars["sem"] / pars.slope, after["sem"])
    np.testing.assert_allclose(after.fitted - after.x, after.residual, atol=1e-10)
    for m in models:
        t = after.loc[m]
        assert len(t) == 73 and (t.x != 0).sum() == 58
        pd.testing.assert_series_equal(t.x, after.loc[BASELINE].x)
        np.testing.assert_allclose(sd["uncalibrated", m] / scale.loc[m].slope, sd["calibrated", m])
        if m == BASELINE:
            continue
        gain = gains.loc[m]
        np.testing.assert_allclose(gain.se, np.hypot(gain.se_toy, gain.se_mc))
        for version, metric in zip(VERSIONS, ["raw", "adjusted"]):
            reduction = 100 * (1 - sd[version, m] / sd[version, BASELINE])
            np.testing.assert_allclose(gain[metric], reduction, atol=1e-9)
            for key, keys in [("B", NAMES[:6]), ("C", NAMES[6:]), ("all", NAMES)]:
                np.testing.assert_allclose(reduction.loc[keys].mean(), summary.loc[(m, key), metric])
    return stats, after.reset_index(), gains


def draw_validation(cfg, meta, stats, pts, gains):
    """Calibrated local tests and nominal checks on all 15 coefficients."""
    models = cfg["models"]
    fig = plt.figure(figsize=cfg["validation_size"])
    L, R = 0.101, 0.991
    edges = [0.960, 0.809, 0.658, 0.507]
    gray = "#7d8184"

    def panel(letter, y):
        fig.text(0.005, y, "(" + letter + ")", fontsize=11, weight="bold", va="top")

    panel("a", edges[0])
    for r, i in enumerate("nrk"):
        for j, k in enumerate([f"B_A{i}", f"B_B{i}"] + [f"C_{i}{z}" for z in "nrk"]):
            w = (R - L) / 5
            x0 = L + j * w
            up = fig.add_axes([x0, edges[r] - 0.085, w, 0.085])
            lo = fig.add_axes([x0, edges[r + 1], w, 0.066])
            up.plot([-5, 5], [-5, 5], ls=(0, (4, 3)), c=gray, lw=0.85)
            lo.axhline(0, ls=(0, (4, 3)), c=gray, lw=0.7)
            for n, (m, (_, c, mk)) in enumerate(models.items()):
                q = pts[(pts.poi == k) & (pts.method == m)].sort_values("x")
                a, b = stats.loc[("calibrated", m, k), ["offset", "slope"]]
                np.testing.assert_allclose(np.polyfit(q.x, q.fitted, 1, w=1 / q["sem"]), [b, a], atol=1e-9)
                x = np.array([q.x.min(), q.x.max()])
                for ax, minus, lim in [(up, 0, 4.6), (lo, 1, 0.32)]:
                    y = q.fitted - minus * q.x
                    assert max(abs(y) + q["sem"]) < lim
                    ax.plot(x, a + (b - minus) * x, c=c, alpha=0.82, lw=0.92, zorder=2)
                    ax.errorbar(
                        q.x,
                        y,
                        yerr=q["sem"],
                        fmt=mk,
                        ms={"o": 6.7, "^": 5, "D": 2.45}[mk],
                        mfc="none" if mk != "D" else c,
                        mew=0.9,
                        ecolor=c,
                        color=c,
                        capsize=[2.6, 1.8, 1.1][n],
                        elinewidth=0.68,
                        zorder=3 + n,
                    )
            up.set(ylim=(-4.6, 4.6), yticks=[-3, 0, 3])
            lo.set(ylim=(-0.32, 0.32), yticks=[-0.2, 0, 0.2])
            up.text(0.055, 0.91, label(k), transform=up.transAxes, va="top", fontsize=10)
            for ax, nm in [(up, "Fitted shift"), (lo, "Bias")]:
                ax.set(xlim=(-4.2, 4.2), xticks=[-3, 0, 3])
                ax.tick_params(
                    labelleft=j == 0,
                    labelbottom=r == 2 and ax == lo,
                    left=j == 0,
                    right=j == 4,
                    top=r == 0 and ax == up,
                    bottom=r == 2 and ax == lo,
                    pad=2,
                )
                if j == 0:
                    ax.set_ylabel(nm + "\n" + r"[$\sigma_{\rm ref}$]", fontsize=8.6, linespacing=1.12)
                    ax.yaxis.set_label_coords(-0.235, 0.5)
                for side, outer in [
                    ("left", j == 0),
                    ("right", j == 4),
                    ("top", ax == up and r == 0),
                    ("bottom", ax == lo and r == 2),
                ]:
                    if not outer:
                        sp = ax.spines[side]
                        sp.set_color(
                            "#b2b4b6"
                            if (side in ["left", "right"] or (side == "top") == (ax == up))
                            else "#d1d1d1"
                        )
                        sp.set_linewidth(0.48)
    fig.text((L + R) / 2, 0.481, r"True shift [$\sigma_{\rm ref}$]", va="center", ha="center", fontsize=9.6)
    handles = [
        Line2D([], [], marker=mk, ms=5 if mk != "D" else 4, color=c, lw=1, label=t)
        for t, c, mk in models.values()
    ]
    handles.append(Line2D([], [], ls="--", c=gray, lw=0.85, label="Ideal response"))
    for filled in [False, True]:
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                ms=4.4,
                ls="-" if filled else "--",
                color="#444444",
                mfc="#444444" if filled else "white",
                lw=1,
                label="Calibrated (b–d)" if filled else "Uncalibrated (b–d)",
            )
        )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.506, 1.0),
        ncol=6,
        frameon=False,
        handletextpad=0.45,
        columnspacing=1.1,
        handlelength=1.8,
        fontsize=8.35,
    )
    base = np.arange(15)
    bottoms = [0.343, 0.208, 0.055]
    axes = []
    for i, (ch, bot, h) in enumerate(zip("bcd", bottoms, [0.119, 0.119, 0.137])):
        ax = fig.add_axes([L, bot, R - L, h])
        axes.append(ax)
        panel(ch, bot + h)
        ax.set(xlim=(-0.5, 14.5), xticks=base, xticklabels=[label(k) for k in NAMES])
        ax.tick_params(axis="x", length=0, labelbottom=i == 2, labelsize=10, pad=4)
        for sep in [2.5, 5.5, 8.5, 11.5]:
            ax.axvline(sep, color="#909090" if sep == 5.5 else "#c7c7c7", lw=0.55, zorder=1)
        ax.yaxis.set_label_coords(-0.055, 0.5)
    pull, cov, red = axes
    pull.axhspan(-1, 1, color="#eeeeee", lw=0, zorder=0)
    pull.axhline(0, color="#999999", lw=0.65)
    pull.set(ylim=(-1.68, 1.68), yticks=[-1, 0, 1], ylabel="Pull")
    confidence = meta["nominal_coverage"]
    bottom, top = np.asarray(meta["coverage_95_counts"]) * 100 / meta["nominal_toys"]
    cov.axhspan(bottom, top, color="#eeeeee", lw=0, zorder=0)
    cov.axhline(100 * confidence, c=gray, lw=0.8, ls="--")
    cov.set(ylim=(62.5, 72.7), yticks=range(64, 73, 2), ylabel="Coverage\n[%]")
    red.set(ylim=(-1.9, 9.95), yticks=range(0, 10, 2), ylabel="Uncertainty\nreduction [%]")
    red.axhline(0, color=gray, lw=0.85, ls="--")
    for ax in axes:
        ax.yaxis.set_minor_locator(MultipleLocator(0.5 if ax == pull else 1))
    for n, (m, (_, c, mk)) in enumerate(models.items()):
        for j, version in enumerate(VERSIONS):
            q = stats.loc[version, m].loc[NAMES]
            x = base + (n - 1) * 0.29 + (j - 0.5) * 0.122
            assert (q["mean"].abs() + q.width).max() < 1.68
            assert q.coverage.between(0.625, 0.727).all()
            opts = dict(color=c, marker=mk, ms=[4, 4.25, 3.45][n], mfc=c if j else "white", mew=0.85, ls="none")
            err = pull.errorbar(x, q["mean"], yerr=q.width, **opts, capsize=1.75, elinewidth=0.77)
            if not j:
                err[2][0].set_linestyle((0, (3, 2)))
            cov.plot(x, 100 * q.coverage, **opts)
        if m != BASELINE:
            q = gains.loc[m].loc[NAMES]
            assert (
                q.raw.between(-1.9, 9.95).all()
                and (q.adjusted - q.se).min() > -1.9
                and (q.adjusted + q.se).max() < 9.95
            )
            x = base + (-0.078 if m == "Oracle3000" else 0.078)
            red.plot(x, q.raw, c=c, alpha=0.67, ls=(0, (4, 2)), lw=1.05, zorder=2)
            red.errorbar(
                x,
                q.adjusted,
                yerr=q.se,
                fmt=mk + "-",
                ms=5 if m == "Oracle3000" else 3.9,
                color=c,
                lw=1.22,
                capsize=2.1,
                elinewidth=1,
                zorder=4,
            )
    return fig
