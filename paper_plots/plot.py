"""Make every paper figure from the frozen tables in data/.

    python plot.py                                   # all figures -> ./output
    python plot.py --only ttbar_history tau_history  # a subset
    python plot.py --output ../Paper_Figures         # write straight into Paper_Figures
    python plot.py --formats png pdf

What each figure shows, its size and labels live in config.py. Colors, names and line styles
live in styles/style.py. Only NumPy, pandas and Matplotlib are needed.
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from config import BASE_STYLE, FIGURES  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=sorted(FIGURES), help="figures to make (default: all)")
    p.add_argument("--output", type=Path, default=REPO / "output")
    p.add_argument("--formats", nargs="+", default=["png"])
    args = p.parse_args()
    for name in args.only or FIGURES:
        module = importlib.import_module(f"figures.{name}")
        written = module.make(FIGURES[name], BASE_STYLE, args.output.resolve(), args.formats)
        print(f"{name}: {len(written)} file(s) -> {args.output / FIGURES[name]['out']}")


if __name__ == "__main__":
    main()
