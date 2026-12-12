"""Pairwise CIEDE2000-like distance (CAM02-UCS) of palettes under normal, deuteranopia, protanopia, tritanopia."""
import itertools, numpy as np
from colorspacious import cspace_convert
from matplotlib.colors import to_rgb
sets = {
 "current (soft blues)": {"pre": "#c2c2c2", "dist": "#66c5ab", "event": "#9ad2f2", "comb": "#66aad1"},
 "A blue/vermilion/green": {"pre": "#9A9A9A", "dist": "#009E73", "event": "#D55E00", "comb": "#0072B2"},
 "B blue/orange/green": {"pre": "#9A9A9A", "dist": "#009E73", "event": "#E69F00", "comb": "#0072B2"},
 "C blue/vermilion/pink": {"pre": "#9A9A9A", "dist": "#CC79A7", "event": "#D55E00", "comb": "#0072B2"},
 "D blue/orange/purple": {"pre": "#9A9A9A", "dist": "#CC79A7", "event": "#E69F00", "comb": "#0072B2"},
}
cvd = {"normal": None, "deutan": "deuteranomaly", "protan": "protanomaly", "tritan": "tritanomaly"}
def ucs(rgb, kind):
    x = np.array(rgb)
    if kind:
        x = np.clip(cspace_convert(x, {"name": "sRGB1+CVD", "cvd_type": kind, "severity": 100}, "sRGB1"), 0, 1)
    return cspace_convert(x, "sRGB1", "CAM02-UCS")
for name, pal in sets.items():
    worst = {}
    for k, kind in cvd.items():
        pts = {c: ucs(to_rgb(h), kind) for c, h in pal.items()}
        pairs = {f"{a}-{b}": float(np.linalg.norm(pts[a] - pts[b])) for a, b in itertools.combinations(pal, 2)}
        m = min(pairs, key=pairs.get); worst[k] = (round(pairs[m], 1), m, round(pairs["event-comb"], 1))
    print(f"{name:26s}", "  ".join(f"{k}: min {v[0]} ({v[1]}), event-comb {v[2]}" for k, v in worst.items()))
