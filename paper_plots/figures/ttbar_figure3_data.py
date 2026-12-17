"""Read Table V and independently reconcile it with the native ttbar evaluations."""
from pathlib import Path

import numpy as np
import pandas as pd

from figure3_config import ABLATION, BINS, DIST, HISTORY, METRICS, RUNS, TABLE, UNFOLD
from figures.common import repo_path
from figures.ttbar_ablation import unfolding_medians
from figures.ttbar_reward_history import load as load_history


def table_from_tex(path):
    text = Path(path).read_text().split(r"\label{tab:ttbar_methods}", 1)[1].split(r"\end{tabular}", 1)[0]
    groups = {row[0]: group for group, row in RUNS.items()}
    records = {}
    for line in text.splitlines():
        fields = [v.strip().strip("$") for v in line.split("%")[0].split(r"\\")[0].split("&")]
        if len(fields) < 2 or fields[1] not in ("DGPO", "PIDM"):
            continue
        if fields[0]:
            group = groups[fields[0]]
        key = (group, fields[1])
        assert key not in records and len(fields) == len(METRICS) + 2
        records[key] = list(map(float, fields[2:]))
    order = pd.MultiIndex.from_product([RUNS, ("DGPO", "PIDM")], names=["information", "training"])
    assert set(records) == set(order)
    return pd.DataFrame([records[k] for k in order], index=order, columns=METRICS)


def native_inputs():
    comp = pd.read_csv(repo_path(ABLATION["data"])).query("protocol == 'native'").set_index("arm")
    fpd = pd.read_csv(repo_path(ABLATION["fpd_full"])).query("protocol == 'native'").set_index("arm")
    bins = pd.read_csv(repo_path(ABLATION["per_bin"])).query("protocol == 'native'")
    return comp, fpd, bins


def history():
    # The existing loader checks the common draw hash, the W1 ratios and all 16-bin medians.
    unc, dist, prov = load_history(HISTORY)
    u = unc.pivot(index=["arm", "step"], columns="observable", values="median")[UNFOLD]
    w = dist.pivot(index=["arm", "step"], columns="observable", values="improvement_pct")[DIST]
    values = w.join(u, validate="one_to_one")
    assert values.index.equals(u.index) and values.notna().all().all()
    assert all((arm, 0) in values.index for arm in HISTORY["arms"])
    steps = sorted(set.intersection(*(set(values.loc[arm].index) for arm in HISTORY["arms"])))
    assert steps[0] == 0 and np.all(np.diff(steps) == 500)
    nu = dist.query("observable == 'nu_pt' and step > 0")
    np.testing.assert_allclose(nu.pretrain_w1, nu.pretrain_w1.iloc[0])
    assert steps == prov["steps"]
    return values, steps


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


def check_methods(table, values, comp, fpd, bins):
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
            f = fpd.loc[arm]
            if f.policy_step == step:
                reductions["fpd"] = 100 * (1 - f.fpd_full / f.baseline_fpd_full)
                np.testing.assert_allclose(f.baseline_fpd_full, fpd.loc[f.baseline_arm, "fpd_full"])
            else:
                # The native classifier FPD file reports 3050. Table V reports 3000.
                assert (arm, step, f.policy_step) == ("classifier", 3000, 3050)
            for metric in METRICS:
                printed = table.loc[(group, training), metric]
                raw = reductions.get(metric, np.nan)
                src = "fpd-full-validation" if metric == "fpd" else source
                if np.isnan(raw):
                    assert metric == "fpd" and arm == "classifier"
                    src = "Table V only"
                else:
                    assert round(raw, 1) == printed, (arm, step, metric, raw, printed)
                checks.append([group, training, arm, step, metric, printed, raw, src])
    assert len(checks) == table.size
    return pd.DataFrame(checks, columns=["information", "training", "arm", "step", "metric",
                                        "table_pct", "recomputed_pct", "validation_source"])


def trajectories(values, steps, checks):
    data = []
    for _, model, (arm, report), _ in RUNS.values():
        at_report = checks[(checks.arm == arm) & (checks.step == report)].set_index("metric")
        xy = ["nu_pt", "pt_t1"]
        for step in sorted(set(steps) | {report}):
            gain = (values.loc[(arm, step), xy] if step in steps else at_report.loc[xy, "recomputed_pct"])
            x, y = 1 - gain.to_numpy(dtype=float) / 100
            if step == report:
                np.testing.assert_allclose([x, y], 1 - at_report.loc[xy, "table_pct"] / 100, atol=0.0005, rtol=0)
            data.append([model, arm, step, x, y, step in steps, step == report])
    return pd.DataFrame(data, columns=["model", "arm", "step", "w1_ratio", "sigma_ratio", "common", "reported"])


def differential(bins):
    arm, step = RUNS["Hybrid"][2]
    d = pd.read_csv(repo_path(BINS["data"])).query("observable == 'pt_t1'").sort_values("bin").copy()
    native = bins[(bins.arm == arm) & (bins.policy_step == step) & (bins.observable == "pt_t1")]
    native = native.sort_values(["mass_bin", "observable_bin"])
    np.testing.assert_array_equal(d[["mtt_bin", "observable_bin"]], native[["mass_bin", "observable_bin"]])
    np.testing.assert_array_equal(d.bin, np.arange(16))
    np.testing.assert_array_equal(4 * d.mtt_bin + d.observable_bin, d.bin)
    np.testing.assert_allclose(d.sigma_pretrained, native.sigma_epoch115)
    np.testing.assert_allclose(d.sigma_dgpo, native.sigma_model)
    d["gain"] = 100 * (1 - d.sigma_dgpo / d.sigma_pretrained)
    np.testing.assert_allclose(d.gain, d.reduction_vs_pretrained_percent, rtol=0, atol=1e-9)
    return d


def load(manuscript=None):
    table = pd.read_csv(repo_path(TABLE), index_col=[0, 1])
    if manuscript:
        live = table_from_tex(manuscript)
        pd.testing.assert_frame_equal(live, table)
        table = live
    comp, fpd, bins = native_inputs()
    values, steps = history()
    checks = check_methods(table, values, comp, fpd, bins)
    points = trajectories(values, steps, checks)
    by_bin = differential(bins)
    hybrid = points[(points.model == "hybrid") & points.reported].iloc[0]
    np.testing.assert_allclose(hybrid.sigma_ratio, np.median(by_bin.sigma_dgpo / by_bin.sigma_pretrained))
    return table, points, by_bin, checks
