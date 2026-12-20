"""Render the current seven-method scorecard at a user-specified output root."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import BASE_STYLE, FIGURES
from figures.ttbar_method_split import make


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    args = parser.parse_args()
    make(FIGURES['ttbar_method_split'], BASE_STYLE, args.folder, ['png','pdf'])
