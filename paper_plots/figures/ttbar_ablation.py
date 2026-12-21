"""Shared TT2L scorecard renderer and canonical seven-method split entry."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from figures.common import figsize, signed, savefig
from styles.style import SCORE_MID, SCORE_NEG, SCORE_POS, TTBAR_DIST_SHORT, TTBAR_UNFOLD_SHORT

DIST_OBS = ["nu_pt", "nu_eta", "nu_phi", "top_mass"]
CMAP = LinearSegmentedColormap.from_list("score", [SCORE_NEG, SCORE_MID, SCORE_POS])


def make(cfg, style, out_root, formats):
    from figures.ttbar_method_split import make as render_split
    return render_split(cfg, style, out_root, formats)


def render_scorecard(cfg, style, out_root, formats, tab, metric, uobs):
    cols = (["fpd_reduction_pct"] + [f"{metric}_{o}_reduction_pct" for o in DIST_OBS]
            + [f"unfold_{o}_median_reduction_pct" for o in uobs])
    group_of = ["distribution"] * (1 + len(DIST_OBS)) + ["unfolding"] * len(uobs)
    headers = ["FPD"] + [TTBAR_DIST_SHORT[o] for o in DIST_OBS] + [TTBAR_UNFOLD_SHORT[o] for o in uobs]
    vals = tab[cols].to_numpy(float)

    # x positions with small gaps between the three column blocks
    gap = 0.25
    xs = np.array([0.0] + [1 + gap + i for i in range(len(DIST_OBS))]
                  + [1 + 2 * gap + len(DIST_OBS) + i for i in range(len(uobs))])
    nfam = tab.family.tolist()
    ys, y = [], 0.0
    for i, f in enumerate(nfam):
        if i and f != nfam[i - 1]:
            y += gap
        ys.append(y); y += 1
    ys = np.array(ys)

    with style.context():
        fig, ax = plt.subplots(figsize=figsize(cfg["width_mm"], cfg["height_mm"]), layout="constrained")
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v, cap = vals[i, j], cfg["color_cap"][group_of[j]]
                c = CMAP(0.5 + 0.5 * np.clip(v / cap, -1, 1))
                ax.add_patch(plt.Rectangle((xs[j], ys[i]), 1, 1, facecolor=c, edgecolor="white", lw=1.0))
                strong = abs(v) / cap > 0.6
                ax.text(xs[j] + 0.5, ys[i] + 0.5, signed(v, 1),
                        ha="center", va="center", color="white" if strong else "#222222")
        ax.set_xlim(xs[0] - 0.02, xs[-1] + 1.02)
        ax.set_ylim(ys[-1] + 1.02, -1.6)
        for j, h in enumerate(headers):
            ax.text(xs[j] + 0.5, -0.12, h, ha="center", va="bottom")
        block_titles = [("", 0, 1),
                        ("Distribution MAE" if metric == "mae" else r"Distribution $W_1$", 1, 1 + len(DIST_OBS)),
                        (r"Unfolded uncertainty (joint with $m_{t\bar{t}}$)", 1 + len(DIST_OBS), len(cols))]
        for title, a, b in block_titles:
            if title:
                ax.text((xs[a] + xs[b - 1] + 1) / 2, -0.85, title, ha="center", va="bottom", fontweight="bold")
                ax.plot([xs[a] + 0.05, xs[b - 1] + 0.95], [-0.78, -0.78], color="#555555", lw=0.6)
        ax.set_yticks(ys + 0.5, tab.method)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        written = savefig(fig, out_root / cfg["out"], cfg.get("stem", "ttbar-method-comparison-scorecard"), formats)
        plt.close(fig)
    return written
