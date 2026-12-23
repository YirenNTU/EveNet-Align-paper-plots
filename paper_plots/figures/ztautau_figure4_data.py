"""Select the calibrated response and coverage, and compare pulls and precision across calibrations."""
import numpy as np
import pandas as pd

from figure4_config import COEFFICIENTS, MODELS, PROVENANCE_SHA256, VALIDATION
from figures.common import repo_path, sha256
from figures.tau_validation import VERSIONS, load as load_validation


def load():
    root = repo_path(VALIDATION["data"])
    if sha256(root / "provenance.json") != PROVENANCE_SHA256:
        raise ValueError("Unexpected spin validation study. Check the manifest and caption.")

    # The upstream loader checks all table hashes, refits the calibration on
    # expected shifts and checks both SD ratios. Only test rows enter points.
    points, fits, pulls, _, precision, meta = load_validation(VALIDATION)
    nominal = meta["nominal_toys"]
    bias = points.loc[points.version == "calibrated"].drop(columns="version").copy()
    bias["bias"] = bias.fitted_shift - bias.true_shift
    bias["se"] = bias.se.abs()
    bias["toys"] = np.where(bias.true_shift == 0, nominal, meta["shifted_toys"])

    # Subtracting x from the fitted response leaves the weighted intercept
    # unchanged and lowers its slope by one. Never apply this line to the data.
    rows = []
    for poi in COEFFICIENTS:
        for method in MODELS:
            a, b = fits["calibrated", poi, method]
            rows.append((poi, method, a, b - 1))
    diagnostics = pd.DataFrame(rows, columns=["poi", "method", "fit_intercept", "fit_slope"])
    bias = diagnostics.merge(bias, on=["poi", "method"], validate="1:m")
    if (bias.loc[bias.poi == "C_kk", "true_shift"] > 0).any():
        raise ValueError("Unexpected upward injection for C_kk")

    index = pd.MultiIndex.from_product([COEFFICIENTS, MODELS, VERSIONS], names=["poi", "method", "version"])
    pulls = pulls.reorder_levels(index.names).loc[index]
    if not (pulls.width > 0).all():
        raise ValueError("Pull widths must be positive")
    calibrated = pulls.xs("calibrated", level="version")
    coverage = calibrated[["coverage"]].reset_index()
    p = coverage.pop("coverage")
    coverage["nominal_toys"] = nominal
    coverage["coverage_pct"] = 100 * p
    coverage["se_pct"] = 100 * np.sqrt(p * (1 - p) / nominal)

    gain = precision.loc[COEFFICIENTS].drop(columns="sigma_ref")
    np.testing.assert_allclose(gain.se, np.hypot(gain.se_toy, gain.se_mc), rtol=1e-10)
    np.testing.assert_allclose(calibrated.mean_se, np.hypot(calibrated.mean_se_toy, calibrated.mean_se_mc))
    return bias, pulls.drop(columns="coverage"), coverage, gain
