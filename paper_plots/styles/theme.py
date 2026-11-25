"""Font / size bundle, adapted from EveNet_Result_Plot/plot_styles/core/theme.py.

Difference from the EveNet version: sizes are in points at the *final printed size*. Figures
here are rendered directly at column width (88 mm or 180 mm), so 7-8 pt text is what the
reader sees; no later down-scaling.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import matplotlib as mpl


@dataclass
class PlotStyle:
    base_font_size: float = 7.5
    axis_label_size: float | None = None
    tick_label_size: float | None = None
    legend_size: float | None = None
    title_size: float | None = None
    line_width: float = 1.2
    axes_line_width: float = 0.6
    dpi: int = 600

    def rc(self) -> dict:
        tick = self.tick_label_size or self.base_font_size * 0.9
        return {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": self.base_font_size,
            "axes.labelsize": self.axis_label_size or self.base_font_size,
            "axes.titlesize": self.title_size or self.base_font_size,
            "xtick.labelsize": tick,
            "ytick.labelsize": tick,
            "legend.fontsize": self.legend_size or tick,
            "legend.frameon": False,
            "axes.linewidth": self.axes_line_width,
            "xtick.major.width": self.axes_line_width,
            "ytick.major.width": self.axes_line_width,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "lines.linewidth": self.line_width,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": self.dpi,
            "pdf.fonttype": 42,
        }

    @contextmanager
    def context(self):
        with mpl.rc_context(rc=self.rc()):
            yield
