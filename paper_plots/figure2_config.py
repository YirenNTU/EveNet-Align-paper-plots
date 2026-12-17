"""Print dimensions, labels and encodings for the independent Figure 2 assets."""
from config import FIGURES

# Neutral target and four swatches from the Z -> tau tau class-yield figure.
# Keys follow the event histograms. The mapping to raw model IDs lives in toy_coverage.
MODELS = {
    # arm: (display name, colour, scatter marker, marker size in points)
    "target":     ("Exact Posterior",          "#CECECE", "o", 6.1),
    "pretrained": ("Diffusion",                "#3A8D8A", "D", 4.8),
    "classifier": ("DGPO (population reward)", "#2B4C7E", "s", 5.2),
    "truth":      ("DGPO (oracle reward)",     "#B86B4B", "^", 6.2),
    "hybrid":     ("DGPO (hybrid reward)",     "#7D5A8C", "P", 6.2),
}

FIGURE2 = {
    **FIGURES["toy_preferences"],
    "labels": {arm: spec[0] for arm, spec in MODELS.items()},
    "colors": {arm: spec[1] for arm, spec in MODELS.items()},
    "markers": {arm: spec[2:] for arm, spec in MODELS.items()},
    "sizes_mm": {
        "legend": (147, 10),
        "scatter": (91, 66),
        "vertical": (86.45, 110),
        "horizontal": (179.25, 44),
        "appendix": (179.25, 65),
    },
    "legend_style": {"handlelength": 1.38, "handleheight": 0.82,
                     "columnspacing": 1.5, "handletextpad": 0.45,
                     "borderpad": 0, "borderaxespad": 0},
    "scatter": {
        "bounds": (0.141, 0.159, 0.841, 0.819),
        "xlim": (0, 45), "ylim": (26.5, 42),
        # Offsets in points from the measured coordinates in the annotated version.
        "offsets": {
            "target": (6, 0, "left", "center"),
            "pretrained": (6, -4, "left", "top"),
            "classifier": (5, 6, "center", "bottom"),
            "truth": (-6, 0, "right", "center"),
            "hybrid": (-11, -6, "center", "top"),
        },
    },
    "pulls": {
        "range": (-4, 4), "n_bins": 16, "ymax": 0.55,
        "shade": "#EDEDED", "fill_alpha": 0.22,
        "normal": {"color": "#222222", "lw": 0.82, "ls": (0, (3.8, 2.1))},
        "bounds": {"vertical": (0.139, 0.095, 0.844, 0.861),
                   "horizontal": (0.068, 0.235, 0.921, 0.535)},
    },
    "whisker_gray": "#686868",  # Keep the thin grey error bars visible on the grey band.
    "appendix_bounds": (0.218, 0.159, 0.769, 0.738),
}
