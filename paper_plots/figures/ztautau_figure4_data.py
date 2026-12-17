"""Reconcile the unbinned distance, nominal Asimov fits and polarization injections."""
import json

import numpy as np
import pandas as pd

from figure4_config import BIAS, CORRELATIONS, FINAL_STEP, HISTORY, INJECTIONS, OBSERVABLES, OFFSETS, RUNS
from figures.common import repo_path, sha256
from figures.tau_history import load as load_history


def endpoints(history):
    """Only two angular evaluations have a matched nominal concurrence fit."""
    path = repo_path(OFFSETS["w1"])
    metrics = json.loads(path.with_name("w1-metrics.json").read_text())
    row = pd.read_csv(path).set_index(["leg", "metric"]).loc[("a", "theta")]
    rows = []
    assert set(OFFSETS["arms"]) == {key for _, key, _ in RUNS.values()}
    with np.load(repo_path(OFFSETS["data"])) as counts:
        for key in ["mc", *(v[1] for v in RUNS.values())]:
            label = f"{key}_a_theta"
            assert counts[label].sum() + counts[label + "_outside"].item() == metrics["settings"]["events"]
    # Use the full unbinned evaluation. The display histograms omit the tails.
    for model, (step, key, _) in RUNS.items():
        w1 = 1000 * metrics["a"][key]["theta"]
        rows.append((model, step, key, w1, history.loc[step, "concurrence_uncertainty"]))
    result = pd.DataFrame(rows, columns=["model", "step", "evaluation", "w1_mrad", "sigma_C"])
    result = result.set_index("model")
    np.testing.assert_allclose(result.loc[["pretrained", "hybrid"], "w1_mrad"],
                               [row.w1_pretrained_mrad, row.w1_dgpo_mrad], rtol=1e-12)
    assert (result[["w1_mrad", "sigma_C"]] > 0).all().all()
    for name, col in (("w1", "w1_mrad"), ("sigma_C", "sigma_C")):
        result[f"{name}_reduction_pct"] = 100 * (1 - result[col] / result.loc["pretrained", col])
    np.testing.assert_allclose(result.loc["hybrid", "w1_reduction_pct"],
                               [metrics["a"]["reduction_pct"]["theta"], row.reduction_pct])
    return result


def injections():
    root = repo_path(BIAS["data"]).parent
    path = root / "fit-results.csv"
    provenance = json.loads((root / "provenance.json").read_text())
    assert sha256(path) == provenance["files"][path.name]["sha256"]
    summary = json.loads((root.parent / "polarized-bias" / "fit-summary.json").read_text())
    curves = {BIAS["curves"][model]: model for model in RUNS}
    raw = pd.read_csv(path)
    selected = raw[raw.curve.isin(curves) & raw.observable.isin(OBSERVABLES)].copy()
    selected["model"] = selected.curve.map(curves)
    selected["P"] = selected["sample"].map(INJECTIONS)
    keys = ["observable", "sample", "model"]
    index = pd.MultiIndex.from_product([OBSERVABLES, INJECTIONS, RUNS], names=keys)
    data = selected.set_index(keys, verify_integrity=True).loc[index].reset_index()
    data["residual"] = data.fit - data.mc_truth
    np.testing.assert_allclose(data.residual, data.fit_minus_truth, rtol=0, atol=1e-12)
    assert (data[["err_down", "err_up"]] > 0).all().all()
    assert (data.groupby(["sample", "observable"]).mc_truth.nunique() == 1).all()
    for r in data.itertuples():
        assert r.curve in provenance["checkpoint_paths"]
        key = RUNS[r.model][2]
        ref = summary[r.sample][key]["bc"][r.observable]
        np.testing.assert_allclose([r.fit, r.err_down, r.mc_truth, r.err_up], ref[:4], rtol=0, atol=1e-12)
    return data[["observable", "sample", "P", "model", "curve", "mc_truth", "fit", "residual",
                 "err_down", "err_up", "mc_truth_se"]]


def load():
    # Reuse the nominal fit checks and retain every archived checkpoint.
    history = load_history({**HISTORY, "step_stride": 1}).set_index("step")
    history = history.loc[:FINAL_STEP]
    np.testing.assert_array_equal(history.index, np.arange(0, FINAL_STEP + 1, HISTORY["step_stride"]))
    spin = history[[f"reduction_pct_{q}" for q in CORRELATIONS]].copy()
    spin.columns = CORRELATIONS
    assert np.isfinite(spin.to_numpy()).all()
    np.testing.assert_array_equal(spin.loc[0], 0)
    return endpoints(history), injections(), spin
