"""Reconcile Table V and the supervised scratch checkpoint with native ttbar evaluations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from figure3_config import (ABLATION, BINS, DIST, FPD_HISTORY, HISTORY, METRICS, OBS,
                            RUNS, SCRATCH, TABLE, TRAINING, UNFOLD, X_METRIC)
from figures.common import repo_path
from figures.ttbar_ablation import load_extra_arm, unfolding_medians
from figures.ttbar_fpd_history import load as load_fpd
from figures.ttbar_reward_history import load as load_history


def table_from_tex(path):
    text = Path(path).read_text().split(r"\label{tab:ttbar_methods}", 1)[1].split(r"\end{tabular}", 1)[0]
    groups = {row[0]: group for group, row in RUNS.items()}
    records = {}
    for line in text.splitlines():
        fields = [v.strip().strip("$") for v in line.split("%")[0].split(r"\\")[0].split("&")]
        if len(fields) < 2 or fields[1] not in TRAINING:
            continue
        if fields[0]:
            group = groups[fields[0]]
        key = (group, fields[1])
        assert key not in records and len(fields) == len(METRICS) + 2
        records[key] = list(map(float, fields[2:]))
    order = pd.MultiIndex.from_product([RUNS, TRAINING], names=["information", "training"])
    assert set(records) == set(order)
    return pd.DataFrame([records[k] for k in order], index=order, columns=METRICS)


def native_inputs():
    comp = pd.read_csv(repo_path(ABLATION["data"])).query("protocol == 'native'").set_index("arm")
    fpd = pd.read_csv(repo_path(ABLATION["fpd_full"])).query("protocol == 'native'").set_index("arm")
    bins = pd.read_csv(repo_path(ABLATION["per_bin"])).query("protocol == 'native'")
    native = json.loads(repo_path(ABLATION["data"]).with_name("method-comparison-provenance.json").read_text())
    return comp, fpd, bins, native


def matched_fpd(prov, native):
    """Use only the FPD measurements with the same predictions as the unfolding fits."""
    tab, meta = load_fpd(FPD_HISTORY)
    assert meta["bundle_sha256"] == native["nominal_bundle_sha256"]
    assert (tab.events == prov["input_events"]).all()
    tab = tab.set_index(["arm", "policy_step"], verify_integrity=True)
    rows = []
    for _, model, (arm, report), _ in RUNS.values():
        # The hybrid run is called nominal in the unfolding archive.
        assert meta["runs"][model]["reported_step"] == report
        for step in sorted(set(prov["steps"]) | {report}):
            row = tab.loc[(model, step)]
            prediction = (prov["inputs"][f"{arm}{step}"] if step in prov["steps"]
                          else native["arms"][f"native/{arm}"])
            assert prediction["step"] == step and row.reported_checkpoint == (step == report)
            assert row.candidates_sha256 == prediction["candidates_sha256"], (arm, step)
            rows.append((arm, step, row.reduction_pct))
    return pd.DataFrame(rows, columns=["arm", "step", "fpd"]).set_index(["arm", "step"])["fpd"]


def history(comp):
    # The existing loader checks the common draw hash, the W1 ratios and all 16-bin medians.
    unc, dist, prov = load_history(HISTORY)
    u = unc.pivot(index=["arm", "step"], columns="observable", values="median")[UNFOLD]
    w = dist.pivot(index=["arm", "step"], columns="observable", values="improvement_pct")[DIST]
    values = w.join(u, validate="one_to_one")
    assert values.index.equals(u.index) and values.notna().all().all()
    assert all((arm, 0) in values.index for arm in HISTORY["arms"])
    steps = sorted(set.intersection(*(set(values.loc[arm].index) for arm in HISTORY["arms"])))
    assert steps[0] == 0 and np.all(np.diff(steps) == FPD_HISTORY["stride"])
    for name in DIST:
        rows = dist[(dist.observable == name) & (dist.step > 0)]
        np.testing.assert_allclose(rows.pretrain_w1, comp.loc["dgpo0", "w1_" + name])
    assert steps == prov["steps"]
    return values, steps, prov


def pidm_population(arm, step, comp, bins):
    extra = ABLATION["extra_arms"][arm]
    assert extra["policy_step"] == step
    root = repo_path(extra["folder"])
    met = pd.read_csv(root / "metrics.csv").set_index("metric")
    by_bin = pd.read_csv(root / "joint-svd-by-bin.csv")
    base = comp.loc[extra["baseline"]]
    key = ["observable", "mass_bin", "observable_bin"]
    ref = bins[bins.arm == extra["baseline"]].set_index(key).sort_index()
    np.testing.assert_allclose(by_bin.set_index(key).sort_index().epoch115_sigma, ref.sigma_epoch115)
    values = {}
    for name in DIST:
        row = met.loc["w1_" + name]
        np.testing.assert_allclose(row.epoch115, base["w1_" + name])
        values[name] = 100 * (1 - row[f"step{step}"] / row.epoch115)
    for name in UNFOLD:
        t = by_bin[by_bin.observable == name]
        assert len(t) == 16
        gain = 100 * (1 - t[f"step{step}_sigma"] / t.epoch115_sigma)
        np.testing.assert_allclose(gain, t.reduction_pct, atol=1e-9)
        values[name] = np.median(gain)
    return values


def check_methods(table, values, comp, fpd, bins, dgpo_fpd):
    checks = []
    for group, (_, _, dgpo, pidm) in RUNS.items():
        for training, (arm, step) in (("DGPO", dgpo), ("PIDM", pidm)):
            source = "native comparison"
            if (arm, step) in values.index:
                reductions = values.loc[(arm, step)].to_dict()
                source = "reward_history_every500"
            elif arm in ABLATION["extra_arms"]:
                reductions = pidm_population(arm, step, comp, bins)
                source = "classifier-pidm-step60"
            else:
                r = comp.loc[arm]
                assert r.policy_step == step and r.baseline == ("dgpo0" if training == "DGPO" else "pidm0")
                assert set(bins.loc[bins.arm == arm, "policy_step"]) == {step}
                reductions = unfolding_medians(bins, arm, UNFOLD)
                for obs in DIST:
                    col = "w1_" + obs
                    reductions[obs] = 100 * (1 - r[col] / comp.loc[r.baseline, col])
                    np.testing.assert_allclose(reductions[obs], r[col + "_reduction_pct"])
            if training == "DGPO":
                reductions["fpd"] = dgpo_fpd.loc[(arm, step)]
                fpd_source = "fpd_history"
            else:
                f = fpd.loc[arm]
                assert f.policy_step == step
                np.testing.assert_allclose(f.baseline_fpd_full, fpd.loc[f.baseline_arm, "fpd_full"])
                reductions["fpd"] = 100 * (1 - f.fpd_full / f.baseline_fpd_full)
                fpd_source = "fpd-full-validation"
            for metric in METRICS:
                printed = table.loc[(group, training), metric]
                raw = reductions[metric]
                src = fpd_source if metric == "fpd" else source
                assert round(raw, 1) == printed, (arm, step, metric, raw, printed)
                checks.append([group, training, arm, step, metric, printed, raw, src])
    assert len(checks) == table.size
    return pd.DataFrame(checks, columns=["information", "training", "arm", "step", "metric",
                                        "table_pct", "recomputed_pct", "validation_source"])


def trajectories(values, steps, checks):
    data = []
    xy = [X_METRIC["metric"], OBS]
    if xy[0] not in values:
        raise ValueError(f"Missing checkpoint evaluations for {xy[0]}")
    for _, model, (arm, report), _ in RUNS.values():
        at_report = checks[(checks.arm == arm) & (checks.step == report)].set_index("metric")
        for step in sorted(set(steps) | {report}):
            gain = values.loc[(arm, step), xy] if step in steps else at_report.loc[xy, "recomputed_pct"]
            x_gain, y = gain.to_numpy(dtype=float)
            if step == report:
                np.testing.assert_allclose([x_gain, y], at_report.loc[xy, "table_pct"], atol=0.05, rtol=0)
            data.append([model, arm, step, 1 - x_gain/100, 1 - y/100, y, step in steps, step == report])
    return pd.DataFrame(data, columns=["model", "arm", "step", X_METRIC["column"], "sigma_ratio",
                                       "median_reduction_pct", "common", "reported"])


def differential(bins, comp, prov, native):
    source = repo_path(BINS["data"])
    d = pd.read_csv(source)
    d = d[d.observable == OBS].sort_values("bin").reset_index(drop=True)
    inputs = json.loads(source.with_name("provenance.json").read_text())["inputs"]
    assert native["nominal_bundle_sha256"] in inputs.values()
    assert native["sample_full"] == prov["input_events"] == comp.fd_events.unique().item()
    assert native["sample_selected"] == prov["selected_events"] == comp.w1_svd_events.unique().item()
    assert d.parton_truth_count.sum() == prov["selected_events"]
    assert f'seed {native["seed"]}' in prov["sampling"]
    for field, tokens in (("sampling", ("K1", "DDIM20")), ("svd", ("kreg=7", "Hunfold(2)"))):
        assert all(token in native[field] and token in prov[field] for token in tokens)

    n = len(BINS["xlabels"][OBS][1])
    m = len(BINS["mtt_labels"])
    assert len(native["joint_binning"][OBS]) == n + 1 and len(native["joint_binning"]["m_tt"]) == m + 1
    np.testing.assert_array_equal(d.bin, np.arange(m*n))
    np.testing.assert_array_equal(d.mtt_bin, d.bin // n)
    np.testing.assert_array_equal(d.observable_bin, d.bin % n)
    assert (d[["sigma_mc_neutrino", "sigma_pretrained"]] > 0).all().all()
    np.testing.assert_allclose(d.sigma_pretrained / d.sigma_mc_neutrino, d.ratio_pretrained_to_mcnu, rtol=1e-12)

    def history_errors(arm, step):
        meta = prov["inputs"][f"{arm}{step}"]
        assert meta["step"] == step
        if step == 0:
            assert meta["candidates_sha256"] == native["arms"]["native/dgpo0"]["candidates_sha256"]
        h = pd.read_csv(repo_path(HISTORY["data"]) / f"{arm}-{step}-unfolding.csv")
        for kind in ("truthnu", "prednu"):
            np.testing.assert_array_equal(h[f"{OBS}_{kind}_truth_content"], d.parton_truth_count)
        np.testing.assert_allclose(h[f"{OBS}_truthnu_unfold_error"], d.sigma_mc_neutrino, rtol=1e-12)
        return h[f"{OBS}_prednu_unfold_error"]

    def native_errors(arm, step):
        meta = native["arms"][f"native/{arm}"]
        assert meta["step"] == step and meta["baseline"] == "dgpo0"
        rows = bins[(bins.arm == arm) & (bins.observable == OBS)].sort_values(["mass_bin", "observable_bin"])
        assert set(rows.policy_step) == {step} and set(rows.baseline) == {"dgpo0"}
        np.testing.assert_array_equal(rows[["mass_bin", "observable_bin"]], d[["mtt_bin", "observable_bin"]])
        np.testing.assert_allclose(rows.sigma_epoch115, d.sigma_pretrained, rtol=1e-12)
        np.testing.assert_allclose(100 * (1 - rows.sigma_model / rows.sigma_epoch115),
                                   rows.reduction_pct, atol=1e-9)
        return rows.sigma_model.to_numpy()

    np.testing.assert_allclose(native_errors("dgpo0", 0), d.sigma_pretrained, rtol=1e-12)
    for _, model, (arm, step), _ in RUNS.values():
        baseline = history_errors(arm, 0)
        np.testing.assert_allclose(baseline, d.sigma_pretrained, rtol=1e-12)
        # The native classifier evaluation is at 3050. Use the measured 3000 draw and its own step 0.
        if step in prov["steps"]:
            sigma = history_errors(arm, step)
        else:
            sigma = native_errors(arm, step)
            baseline = d.sigma_pretrained
        assert np.isfinite(sigma).all() and (sigma > 0).all()
        d[f"sigma_{model}"] = sigma
        d[f"ratio_{model}_to_mcnu"] = sigma / d.sigma_mc_neutrino
        d[f"reduction_{model}_pct"] = 100 * (1 - sigma / baseline)
    np.testing.assert_allclose(d.sigma_hybrid, d.sigma_dgpo, rtol=1e-12)
    np.testing.assert_allclose(d.ratio_hybrid_to_mcnu, d.ratio_dgpo_to_mcnu, rtol=1e-12)
    np.testing.assert_allclose(d.reduction_hybrid_pct, d.reduction_vs_pretrained_percent, atol=1e-9)
    return d.drop(columns=["sigma_dgpo", "ratio_dgpo_to_mcnu", "reduction_vs_pretrained_percent"])


def scratch_result(comp, bins, native, by_bin):
    """Add the supervised checkpoint's bin measurements using the matched EveNet draw."""
    arm = SCRATCH["arm"]
    spec = ABLATION["extra_arms"][arm]
    folder = repo_path(spec["folder"])
    meta = json.loads((folder / "provenance.json").read_text())
    ref = native["arms"][meta["baseline"]]
    assert meta["candidates_sha256"]["epoch115"] == ref["candidates_sha256"]
    assert meta["reference_policy"] == ref["policy_sha256"]
    assert meta["identity"]["batch_size"] == ref["chunk"]
    assert meta["identity"]["selection"] == "min_val_loss"
    assert meta["binning"] == native["joint_binning"] and meta["unfolding"] == native["svd"]
    assert meta["full_fpd"] == native["fd"] and meta["w1"] == native["w1"]

    # Use full-sample FPD, as for the three DGPO trajectories, regardless of scorecard options.
    jet = pd.read_csv(repo_path(ABLATION["jetnet_fpd"])).query("protocol == 'native'").set_index("arm")
    head, w1, med = load_extra_arm({**ABLATION, "fpd": "full"}, arm, spec, comp, bins, jet)
    rows = pd.read_csv(folder / "joint-svd-by-bin.csv")
    rows = rows[rows.observable == OBS].sort_values(["mass_bin", "observable_bin"])
    np.testing.assert_array_equal(rows[["mass_bin", "observable_bin"]], by_bin[["mtt_bin", "observable_bin"]])
    np.testing.assert_allclose(rows.epoch115_sigma, by_bin.sigma_pretrained, rtol=1e-12)
    sigma = rows[spec["column"] + "_sigma"].to_numpy()
    assert np.isfinite(sigma).all() and (sigma > 0).all()
    by_bin[f"sigma_{arm}"] = sigma
    by_bin[f"ratio_{arm}_to_mcnu"] = sigma / by_bin.sigma_mc_neutrino
    by_bin[f"reduction_{arm}_pct"] = 100 * (1 - sigma / by_bin.sigma_pretrained)
    np.testing.assert_allclose(by_bin[f"reduction_{arm}_pct"].median(), med[OBS], atol=1e-9)
    return {"fpd": head["fpd_reduction_pct"], **w1, **med}


def load(manuscript=None):
    table = pd.read_csv(repo_path(TABLE), index_col=[0, 1])
    if manuscript:
        live = table_from_tex(manuscript)
        pd.testing.assert_frame_equal(live, table)
    comp, fpd, bins, native = native_inputs()
    values, steps, prov = history(comp)
    dgpo_fpd = matched_fpd(prov, native)
    values["fpd"] = dgpo_fpd
    checks = check_methods(table, values, comp, fpd, bins, dgpo_fpd)
    points = trajectories(values, steps, checks)
    by_bin = differential(bins, comp, prov, native)
    for group, (_, model, (arm, step), _) in RUNS.items():
        report = points[points.reported & (points.model == model)]
        assert report.arm.item() == arm and report.step.item() == step
        gain = by_bin[f"reduction_{model}_pct"].median()
        np.testing.assert_allclose(report.median_reduction_pct.item(), gain, atol=1e-9, rtol=0)
        assert round(gain, 1) == table.loc[(group, "DGPO"), OBS]
    # Scratch has one selected epoch and no preference updates or guidance.
    scratch = scratch_result(comp, bins, native, by_bin)
    index = pd.MultiIndex.from_tuples([(SCRATCH["label"], SCRATCH["guidance"])])
    first = pd.DataFrame([scratch], index=index, columns=METRICS).round(1)
    heatmap = pd.concat([first, table.swaplevel().loc[list(TRAINING)]])
    heatmap.index.names = ["training", "guidance"]
    assert heatmap.index.is_unique and heatmap.notna().all().all()
    return heatmap, points, by_bin, checks
