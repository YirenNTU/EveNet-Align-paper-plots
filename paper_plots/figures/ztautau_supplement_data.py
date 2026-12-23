"""Validate the angular distributions, nominal Asimov fits and supplementary injection fits."""
import json

import numpy as np
import pandas as pd

from figure4_supplement_config import (BIAS, CORRELATIONS, FINAL_STEP, HISTORY, HOLDOUT, INJECTIONS,
                            OBSERVABLES, OFFSETS, OVERLAP, POLARIZATIONS, RUNS)
from figures.common import repo_path, sha256
from figures.tau_history import load as load_history
from figures.tau_final import load as load_final
from figures.ztautau_polarization_shapes import load as load_shapes
from prepare.ttbar_joint_rank import rank_candidates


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


def polarization():
    """Read already signed leg counts. Keep all three curves on the same overlap events."""
    root = repo_path(BIAS["data"]).parent
    provenance = json.loads((root / "provenance.json").read_text())
    for name in ("shapes.csv", "shape-tv.csv", "shape-tv-summary.json"):
        assert sha256(root / name) == provenance["files"][name]["sha256"]
    raw = load_shapes({**BIAS, "selection": "overlap"})
    assert set(raw.selection) == {"overlap"}
    keys = ["sample", "group", "bin"]
    index = pd.MultiIndex.from_product(
        [("sm", *INJECTIONS), BIAS["groups"], range(OVERLAP["bins"])], names=keys)
    raw = raw.set_index(keys + ["model"], verify_integrity=True)
    counts = raw.legs.unstack("model").loc[index]
    totals = counts.groupby(level=["sample", "group"]).transform("sum")
    probabilities = counts / totals
    # Validate the denominators and the original physical edges for every curve.
    bins = raw.xs("target", level="model").loc[index, ["low", "high", "selected_events", "selected_legs"]]
    expected = index.get_level_values("sample").map(OVERLAP["events"])
    np.testing.assert_array_equal(bins.selected_events, expected)
    np.testing.assert_array_equal(counts.groupby(level="sample").sum().target,
                                  2 * pd.Series(OVERLAP["events"]).sort_index())
    edges = np.linspace(-1, 1, OVERLAP["bins"] + 1)
    i = index.get_level_values("bin")
    np.testing.assert_allclose(bins[["low", "high"]], np.c_[edges[i], edges[i+1]], atol=1e-14)
    for model in BIAS["curves"]:
        curve = raw.xs(model, level="model").loc[index]
        pd.testing.assert_frame_equal(curve[bins.columns], bins)
        np.testing.assert_array_equal(totals[model], bins.selected_legs)
        np.testing.assert_allclose(probabilities[model], curve.fraction, rtol=0, atol=1e-14)

    bins = bins.join(probabilities)
    # Align the SM subtraction by signed bin and decay, before any density conversion.
    metrics = {}
    for model, prefix in OVERLAP["metric_columns"].items():
        error = probabilities[model] - probabilities.target
        polarized = error.drop("sm", level="sample")
        delta = polarized - error.loc["sm"]
        bins[f"{model}_delta_pp"] = 100 * delta
        for kind, values in (("tv", polarized), ("shift_error", delta)):
            metrics[f"{prefix}_{kind}_pp"] = 50 * values.abs().groupby(level=["sample", "group"]).sum()
    pairs = pd.MultiIndex.from_product([INJECTIONS, BIAS["groups"]], names=["sample", "group"])
    metrics = pd.DataFrame(metrics).loc[pairs]
    reference = pd.read_csv(root / "shape-tv.csv").query("selection == 'overlap'")
    reference = reference.set_index(["sample", "decay"], verify_integrity=True)
    assert len(reference) == len(metrics) == len(INJECTIONS) * len(BIAS["groups"])
    np.testing.assert_allclose(metrics, reference.loc[metrics.index, metrics.columns], rtol=0, atol=1e-11)
    # Discrete W1 for masses at the saved bin centers, not the unbinned observable in (a).
    centers = ((bins.low + bins.high) / 2).unstack("bin").loc[pairs].to_numpy()
    for model, prefix in OVERLAP["metric_columns"].items():
        error = (probabilities[model] - probabilities.target).unstack("bin").loc[pairs]
        cdf_gap = np.abs(error.to_numpy().cumsum(axis=1)[:, :-1])
        metrics[f"{prefix}_w1_binned"] = (cdf_gap * np.diff(centers, axis=1)).sum(axis=1)
    means = metrics.mean().to_dict()
    means["relative_reduction_pct"] = 100 * (1 - means["phypo_tv_pp"] / means["pretrain_tv_pp"])
    summary = json.loads((root / "shape-tv-summary.json").read_text())
    for key, value in summary["selections"]["overlap"].items():
        np.testing.assert_allclose(means[key], value, rtol=0, atol=1e-11)
    means["shift_difference_pp"] = means["phypo_shift_error_pp"] - means["pretrain_shift_error_pp"]
    # Only the dedicated overlap file contains the paired intervals for this selection.
    paired = json.loads((root / "overlap-bootstrap.json").read_text())
    assert paired["selection"] == "overlap" and paired["replicates"] == summary["bootstrap"]["replicates"]
    result = {"six_shape_means": means, "paired_event_bootstrap": paired}
    return bins, metrics, result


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


def holdout(spin):
    """Check the validation ranks and keep the two matched holdout fits separate."""
    results, meta = load_final(HOLDOUT)
    path = repo_path(HOLDOUT["lock"])
    lock = json.loads(path.read_text())
    selection = path.with_name("selection.csv")
    assert sha256(selection) == lock["selection_sha256"]
    assert sha256(repo_path(HISTORY["data"])) == lock["validation_history_sha256"]
    scan = pd.read_csv(selection).sort_values("step")
    np.testing.assert_array_equal(scan.step, spin.index[1:])
    np.testing.assert_allclose(scan[[f"{q}_reduction_pct" for q in CORRELATIONS]], spin.iloc[1:], atol=1e-9)
    scores = spin.iloc[1:].median(axis=1).to_numpy()
    np.testing.assert_allclose(scores, scan.median_Cij_reduction_pct, atol=1e-9)
    ranked, winners = rank_candidates(scan.assign(score_pct=scores))
    np.testing.assert_array_equal(ranked.rank_fpd + ranked.rank_unfold, scan.rank_sum)
    step = meta["candidate_step"]
    assert winners["ztautau"] == step == scan.loc[scan.selected, "step"].item()
    for group in ("training", "monitor", "historical_validation"):
        assert meta["selection"][f"{group}_overlap"] == 0
    assert meta["sampling"]["events"] == meta["selection"]["sampled"]
    gains = results.improvement_pct
    polar = gains.loc[[f"sigma_{q}" for q in POLARIZATIONS]]
    spin_gains = {q: gains.loc["sigma_" + q.replace("C_", "C")] for q in CORRELATIONS}
    summary = dict(polarization=polar.median(), spin_correlation=np.median(list(spin_gains.values())),
                   concurrence=gains.loc["concurrence_uncertainty"])
    return pd.Series(dict(step=step, events=meta["sampling"]["events"], **summary, **spin_gains))


def load():
    # Reuse the nominal fit checks and retain every archived checkpoint.
    history = load_history({**HISTORY, "step_stride": 1}).set_index("step")
    history = history.loc[:FINAL_STEP]
    np.testing.assert_array_equal(history.index, np.arange(0, FINAL_STEP + 1, HISTORY["step_stride"]))
    spin = history[[f"reduction_pct_{q}" for q in CORRELATIONS]].copy()
    spin.columns = CORRELATIONS
    assert np.isfinite(spin.to_numpy()).all()
    np.testing.assert_array_equal(spin.loc[0], 0)
    # Reduce each coefficient relative to its own baseline before taking the median.
    polar = history[[f"reduction_pct_{q}" for q in POLARIZATIONS]]
    overview = pd.DataFrame(index=history.index)
    for name, group in (("polarization", polar), ("spin_correlation", spin)):
        # The envelope spans every coefficient at this checkpoint.
        overview[name + "_min"] = group.min(axis=1, skipna=False)
        overview[name] = group.median(axis=1, skipna=False)
        overview[name + "_max"] = group.max(axis=1, skipna=False)
    overview["concurrence"] = history["reduction_pct_concurrence_uncertainty"]
    assert np.isfinite(overview.to_numpy()).all()
    np.testing.assert_array_equal(overview.loc[0], 0)
    return endpoints(history), injections(), spin, overview
