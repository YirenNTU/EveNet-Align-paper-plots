"""Compare pulls, coverage and precision before and after calibrating the spin response."""
import json

import numpy as np
import pandas as pd

from figure4_config import (ABLATION, ABLATION_SHA256, BASELINE, COEFFICIENTS, COMBINED,
                            COVERAGE, FAMILIES, MODELS, PROVENANCE_SHA256, VALIDATION)
from figures.common import repo_path, sha256
from figures.tau_validation import VERSIONS, load as load_validation


def reward_summary(gain):
    """Read paired group means. The oracle export has no per-coefficient entries."""
    root = repo_path(ABLATION["data"])
    manifest = root / "provenance.json"
    if sha256(manifest) != ABLATION_SHA256:
        raise ValueError("Unexpected reward comparison. Check checkpoints and sample.")
    meta = json.loads(manifest.read_text())
    validation = json.loads((repo_path(VALIDATION["data"]) / "provenance.json").read_text())
    if (meta["events"], meta["nominal_toys"]) != (validation["held_out_events"], validation["nominal_toys"]):
        raise ValueError("Inconsistent spin sample or toy count")
    source = root / "precision.csv"
    if sha256(source) != meta["table_sha256"][source.name]:
        raise ValueError("Unexpected reward precision table")
    table = pd.read_csv(source, float_precision="round_trip").set_index(["method", "group"], verify_integrity=True)
    expected = pd.MultiIndex.from_product([ABLATION["arms"], FAMILIES], names=table.index.names)
    if set(table.index) != set(expected) or not table.reference.eq(BASELINE).all():
        raise ValueError("Unexpected reward checkpoints, groups or reference")
    np.testing.assert_allclose(table.se, np.hypot(table.se_toy, table.se_mc))
    for key, names in FAMILIES.items():
        means = gain.loc[names, ["reduction_raw", "reduction_calibrated"]].mean()
        row = table.loc[(COMBINED, key)]
        np.testing.assert_allclose([row.raw, row.adjusted], means, atol=1e-10, rtol=0)
    return table.loc[expected]


def coverage_table(pulls, n, nominal, level):
    """Pointwise binomial quantiles conditional on the fixed calibration and response."""
    if n <= 0 or not (0 < nominal < 1 and 0 < level < 1):
        raise ValueError("Invalid binomial reference parameters")
    # P(k)/P(k-1) = (n+1-k)/k * p/(1-p). Scale at the mode to avoid underflow at k=0.
    k = np.arange(1, n+1)
    log_mass = np.r_[0, np.cumsum(np.log((n+1-k)/k * nominal/(1-nominal)))]
    cdf = np.cumsum(np.exp(log_mass - log_mass.max()))
    tail = (1-level)/2
    lo, median, hi = np.searchsorted(cdf/cdf[-1], [tail, 0.5, 1-tail])

    table = pulls[["coverage"]].reset_index()
    p = table.pop("coverage")
    hits = (n*p).round().astype(int)
    np.testing.assert_allclose(hits/n, p, atol=1e-12, rtol=0)
    return table.assign(nominal_toys=n, covered=hits, coverage_pct=100*hits/n,
                        se_pct=100*np.sqrt(p*(1-p)/n), nominal_pct=100*nominal,
                        level=level, low_pct=100*lo/n, median_pct=100*median/n,
                        high_pct=100*hi/n, in_band=hits.between(lo, hi))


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
    coverage = coverage_table(pulls, nominal, **COVERAGE)

    gain = precision.loc[COEFFICIENTS].drop(columns="sigma_ref")
    np.testing.assert_allclose(gain.se, np.hypot(gain.se_toy, gain.se_mc), rtol=1e-10)
    np.testing.assert_allclose(calibrated.mean_se, np.hypot(calibrated.mean_se_toy, calibrated.mean_se_mc))
    return bias, pulls.drop(columns="coverage"), coverage, gain
