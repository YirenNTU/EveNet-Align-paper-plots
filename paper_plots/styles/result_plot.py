"""EveNet_Result_Plot look (github.com/EveNet-HEP/EveNet_Result_Plot, plot_styles/core), for figures that use it.

Copied rules, not imported, so this repository stays self-contained:
- theme.py PlotStyle: font sizes set on a large canvas (base 20, ticks 19, legend 17) and the figure scaled down in
  LaTeX; pdf.fonttype 42.
- style_axis.py apply_nature_axis_style(full_axis=True): all four spines, width 1.5, black; ticks outward on the
  bottom and left only, length 5, width 1.5, pad 3; label pad 4; no grid.
- ad_mass.py: histograms drawn with stairs at linewidth 3, minor ticks on, ratio panel attached (hspace 0),
  zero line in grey 0.35, dashed.
- legend.py: frameless legend rows above the axes, handletextpad 0.4, columnspacing 1.5.
- style.py BASE_MODEL_COLORS: Nominal #0072B2, Sup(Cls) #56B4E9, XGBoost #009E73, Ref. #9A9A9A.
"""
from __future__ import annotations

from contextlib import contextmanager

import matplotlib as mpl

LINE_WIDTH = 3.0
REF_LINE_WIDTH = 2.6
SPINE_WIDTH = 1.5


@contextmanager
def context(base: float = 20.0, ticks: float = 19.0, legend: float = 17.0):
    rc = {
        "font.family": "DejaVu Sans",
        "font.size": base,
        "axes.labelsize": base,
        "axes.titlesize": base * 1.05,
        "xtick.labelsize": ticks,
        "ytick.labelsize": ticks,
        "legend.fontsize": legend,
        "legend.frameon": False,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.5,
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": SPINE_WIDTH,
        "axes.grid": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    with mpl.rc_context(rc):
        yield


def style_axis(ax, *, minor: bool = True) -> None:
    """apply_nature_axis_style(full_axis=True), plus ad_mass.py minor ticks."""
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(SPINE_WIDTH)
        s.set_edgecolor("black")
    ax.tick_params(axis="both", which="major", direction="out", length=5, width=SPINE_WIDTH, pad=3,
                   bottom=True, top=False, left=True, right=False)
    if minor:
        ax.minorticks_on()
        ax.tick_params(axis="both", which="minor", direction="out", length=3, width=1.0,
                       bottom=True, top=False, left=True, right=False)
    ax.xaxis.labelpad = 4
    ax.yaxis.labelpad = 4


def minus(v, _=None) -> str:
    return f"{v:g}".replace("-", "−")


def soften(hex_color: str, alpha: float) -> str:
    """The color a fill of `hex_color` at opacity `alpha` shows on white, as an opaque color for lines.

    The user preferred the tone of the filled small-multiple figures (alpha 0.6) and kept it for overlaid lines
    (2026-12-10).
    """
    from matplotlib.colors import to_hex, to_rgb
    r = [alpha * c + (1 - alpha) for c in to_rgb(hex_color)]
    return to_hex(r)
