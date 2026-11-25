"""Small helpers shared by all figure modules."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from styles.style import MM

REPO = Path(__file__).resolve().parents[1]


def repo_path(rel: str) -> Path:
    return REPO / rel


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def figsize(width_mm: float, height_mm: float) -> tuple[float, float]:
    return width_mm * MM, height_mm * MM


def select_steps(steps, stride: int, include_last: bool) -> list[int]:
    """Steps on the stride grid, plus the latest available step if requested."""
    steps = sorted(int(s) for s in set(steps))
    chosen = [s for s in steps if s % stride == 0]
    if include_last and steps[-1] not in chosen:
        chosen.append(steps[-1])
    return chosen


def annotate_final(ax, value: float, *, loc: str = "upper left") -> None:
    """One line with the final improvement, e.g. '+4.2%' (handoff rule for training histories)."""
    x, ha = (0.03, "left") if "left" in loc else (0.97, "right")
    y, va = (0.95, "top") if "upper" in loc else (0.05, "bottom")
    ax.text(x, y, signed(value, 1) + "%", transform=ax.transAxes, ha=ha, va=va)


def signed(value: float, digits: int) -> str:
    """'+1.2' / '\u22121.2' with a typographic minus; tiny values print as 0.0."""
    s = f"{value:+.{digits}f}"
    if float(s) == 0:
        return f"{0:.{digits}f}"
    return s.replace("-", "\u2212")


def clean_ticks(ax) -> None:
    """Integer step ticks (in 10^3) and integer percentage ticks."""
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace("-", "\u2212"))


def zero_line(ax, label: str | None = None):
    return ax.axhline(0.0, color="black", ls="--", lw=0.8, label=label, zorder=1)


def padded_limits(values, pad_frac: float = 0.12, include_zero: bool = True) -> tuple[float, float]:
    v = np.asarray(values, float)
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    if include_zero:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    span = hi - lo or 1.0
    return lo - pad_frac * span, hi + pad_frac * span


def write_outputs(out_dir: Path, *, tables: dict[str, pd.DataFrame], caption: str, provenance: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / name, index=False)
    (out_dir / "CAPTION.md").write_text(caption.strip() + "\n")
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")


def savefig(fig, out_dir: Path, stem: str, formats) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out_dir / f"{stem}.{fmt}"
        fig.savefig(p)
        paths.append(p)
    return paths
