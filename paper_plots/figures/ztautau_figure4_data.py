"""Compare pulls, coverage and precision before and after calibrating the spin response."""
import json

import numpy as np
import pandas as pd

from figure4_config import (ABLATION, ABLATION_SHA256, BASELINE, COEFFICIENTS, COMBINED,
                            COVERAGE, FAMILIES, MODELS, PROVENANCE_SHA256, VALIDATION)
from figures.common import repo_path, sha256
from figures.tau_reward_validation import load_comparison
from figures.tau_validation import VERSIONS, line, load as load_validation


def reward_tables():
    """Load paired results for both checkpoints against the same EveNet reference."""
    root = repo_path(ABLATION["data"])
    manifest = root / "provenance.json"
    if sha256(manifest) != ABLATION_SHA256:
        raise ValueError("Unexpected reward comparison. Check checkpoints and sample.")
    meta = json.loads(manifest.read_text())
    if set(meta["checkpoints"]) != set(MODELS) or meta["nominal_coverage"] != COVERAGE["nominal"]:
        raise ValueError("Unexpected checkpoints or nominal coverage")
    for name, digest in meta["table_sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Unexpected digest for {name}")
    summary = pd.read_csv(root / "precision.csv", float_precision="round_trip").set_index(["method", "group"])
    methods = [m for m in MODELS if m != BASELINE]
    expected = pd.MultiIndex.from_product([methods, FAMILIES], names=summary.index.names)
    if not summary.index.is_unique or set(summary.index) != set(expected) or not summary.reference.eq(BASELINE).all():
        raise ValueError("Unexpected reward checkpoints, groups or reference")
    np.testing.assert_allclose(summary.se, np.hypot(summary.se_toy, summary.se_mc))
    stats, points, gains = load_comparison(root, MODELS, summary)
    order = pd.MultiIndex.from_product([methods, COEFFICIENTS], names=gains.index.names)
    gains = gains.loc[order]
    spreads = pd.read_csv(root / "uncertainty.csv").set_index(["version", "method", "poi"]).toy_sd
    raw = spreads.loc["uncalibrated"]
    gains["sd_evenet"] = raw.loc[BASELINE].reindex(order, level="poi")
    gains["sd_dgpo"] = raw.loc[order]
    return stats, points, gains, summary.loc[expected], meta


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
    stats, points, gains, summary, meta = reward_tables()
    nominal = meta["nominal_toys"]
    bias = points.rename(columns={"requested_step": "requested_shift", "x": "true_shift",
                                  "fitted": "fitted_shift", "sem": "se", "residual": "bias"})
    fits = stats.loc["calibrated", ["offset", "slope"]]
    bias = bias.join(fits, on=["method", "poi"], validate="m:1")
    bias["fit_intercept"] = bias.pop("offset")
    bias["fit_slope"] = bias.pop("slope") - 1
    bias["toys"] = np.where(bias.true_shift == 0, nominal, meta["shifted_toys"])
    if (bias.loc[bias.poi == "C_kk", "true_shift"] > 0).any():
        raise ValueError("Unexpected upward injection for C_kk")
    for key, group in bias.groupby(["method", "poi"]):
        measured = line(group.true_shift, group.fitted_shift, group.se)
        np.testing.assert_allclose(measured, fits.loc[key], atol=1e-9)

    index = pd.MultiIndex.from_product([COEFFICIENTS, MODELS, VERSIONS], names=["poi", "method", "version"])
    pulls = stats.reorder_levels(index.names).loc[index, ["mean", "mean_se", "width", "width_se", "coverage"]]
    if not (pulls.width > 0).all():
        raise ValueError("Pull widths must be positive")
    coverage = coverage_table(pulls, nominal, **COVERAGE)
    np.testing.assert_allclose(coverage[["low_pct", "high_pct"]].iloc[0] * nominal / 100,
                               meta["coverage_95_counts"])

    # Check continuity with the original two-model export, including its independent calibration fits.
    root = repo_path(VALIDATION["data"])
    if sha256(root / "provenance.json") != PROVENANCE_SHA256:
        raise ValueError("Unexpected spin validation study. Check the manifest and caption.")
    _, _, original, _, precision, validation = load_validation(VALIDATION)
    if (meta["events"], nominal) != (validation["held_out_events"], validation["nominal_toys"]):
        raise ValueError("Inconsistent spin sample or toy count")
    np.testing.assert_allclose(gains.loc[COMBINED].loc[COEFFICIENTS, ["raw", "adjusted", "se"]],
                               precision.loc[COEFFICIENTS, ["reduction_raw", "reduction_calibrated", "se"]], atol=1e-10)
    original = original.reorder_levels(index.names)
    np.testing.assert_allclose(pulls.loc[original.index], original[pulls.columns], atol=1e-10)
    # The oracle export reports only the total standard error of the pull mean.
    pulls = pulls.join(original[["mean_se_toy", "mean_se_mc"]], how="left")
    return bias, pulls.drop(columns="coverage"), coverage, gains, summary
