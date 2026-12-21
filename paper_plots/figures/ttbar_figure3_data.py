"""Separate the retrospective selection trajectories from locked evaluation results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from figure3_config import (BINS, DIST, FPD_HISTORY, HISTORY, LAYOUT, METRICS, OBS,
                            RUNS, SCRATCH, SPLIT, TRAINING, UNFOLD, X_METRIC)
from figures.common import repo_path, sha256
from figures.ttbar_fpd_history import load as load_fpd
from figures.ttbar_method_split import additional, scratch_loss
from figures.ttbar_reward_ablation import load as load_rewards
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


def trajectories(scan, lock, digest):
    """Match each FPD measurement to its own selection-set unfolding and prediction."""
    fpd, fmeta = load_fpd(FPD_HISTORY)
    unc, _, umeta = load_history(HISTORY)
    for meta in (fmeta, umeta):
        assert meta["selection_lock_sha256"] == digest and meta["subset"] == "selection"
        assert meta["split_sha256"] == lock["split_sha256"] and meta["winners"] == lock["winners"]
        assert (meta["events"], meta["selected_events"]) == (lock["selection"], lock["selection_after_cuts"])
    assert (fpd.events == lock["selection"]).all()
    fpd = fpd.set_index(["arm", "policy_step"], verify_integrity=True)
    med = unc.pivot(index=["arm", "step"], columns="observable", values="median")
    np.testing.assert_allclose(med.loc[scan.index, UNFOLD], scan[UNFOLD], rtol=0, atol=1e-9)
    np.testing.assert_allclose(med.xs(0, level="step"), 0, atol=1e-9)
    hashes = {(r["arm"], r["step"]): r["candidates_sha256"] for r in lock["predictions"]}
    stride = LAYOUT["display_stride"]
    assert stride % lock["stride"] == 0
    points = []
    for _, model, arm, _ in RUNS.values():
        for step, row in fpd.loc[model].iterrows():
            selected = step == lock["winners"][arm]
            assert row.reported_checkpoint == selected
            assert row.candidates_sha256 == hashes[arm, step] == umeta["inputs"][f"{arm}{step}"]["candidates_sha256"]
            if step:
                np.testing.assert_allclose(row.fpd, scan.loc[(arm, step), "fpd"], rtol=1e-12)
            y = med.loc[(arm, step), OBS]
            shown = step % stride == 0 or selected or step == lock["last"][arm]
            points.append([model, arm, step, row.fpd_ratio, 1-y/100, y, selected, shown])
    assert len(points) == len(med) == len(scan) + len(RUNS)
    return pd.DataFrame(points, columns=["model", "arm", "step", X_METRIC["column"], "sigma_ratio",
                                         "median_reduction_pct", "reported", "displayed"])


def differential(folder, lock, digest):
    """Build every leading-top step from the 70% subset and its own MC reference."""
    source = repo_path(BINS["data"])
    meta = json.loads(source.with_name("provenance.json").read_text())
    assert meta["selection_lock_sha256"] == digest and meta["subset"] == "evaluation"
    assert meta["split_sha256"] == lock["split_sha256"]
    assert (meta["input_events"], meta["selected_events"]) == (lock["evaluation"], lock["evaluation_after_cuts"])
    assert meta["best_step"] == lock["winners"]["nominal"]
    for item in meta["inputs"].values():
        assert item in lock["predictions"]
    d = pd.read_csv(source)
    d = d[d.observable == OBS].sort_values("bin").reset_index(drop=True)
    n = len(BINS["xlabels"][OBS][1])
    np.testing.assert_array_equal(d.bin, np.arange(n * len(BINS["mtt_labels"])))
    np.testing.assert_array_equal(d.bin, n*d.mtt_bin + d.observable_bin)
    assert d.parton_truth_count.sum() == meta["selected_events"]
    assert (d[["sigma_mc_neutrino", "sigma_pretrained"]] > 0).all().all()
    np.testing.assert_allclose(d.sigma_pretrained / d.sigma_mc_neutrino, d.ratio_pretrained_to_mcnu, rtol=1e-12)
    bins = pd.read_csv(folder / "evaluation-bins.csv")
    for _, model, arm, _ in RUNS.values():
        rows = bins[(bins.arm == arm) & (bins.observable == OBS)].sort_values(["mass_bin", "observable_bin"])
        assert set(rows.step) == {lock["winners"][arm]}
        np.testing.assert_array_equal(rows[["mass_bin", "observable_bin"]], d[["mtt_bin", "observable_bin"]])
        np.testing.assert_allclose(rows.epoch115_sigma, d.sigma_pretrained, rtol=1e-12)
        sigma = rows.dgpo_sigma.to_numpy()
        d[f"sigma_{model}"] = sigma
        d[f"ratio_{model}_to_mcnu"] = sigma / d.sigma_mc_neutrino
        d[f"reduction_{model}_pct"] = 100 * (1 - sigma / d.sigma_pretrained)
    np.testing.assert_allclose(d.sigma_hybrid, d.sigma_dgpo, rtol=1e-12)
    np.testing.assert_allclose(d.ratio_hybrid_to_mcnu, d.ratio_dgpo_to_mcnu, rtol=1e-12)
    np.testing.assert_allclose(d.reduction_hybrid_pct, d.reduction_vs_pretrained_percent, atol=1e-9)
    return d.drop(columns=["sigma_dgpo", "ratio_dgpo_to_mcnu", "reduction_vs_pretrained_percent"])


def evaluation(methods, folders, lock, bins):
    """Reconcile seven independently recomputed rows with the upstream comparison table."""
    root = folders["reward"].parent
    meta = json.loads((root / "method-comparison-provenance.json").read_text())
    assert meta["subset"] == "evaluation" and meta["split_sha256"] == lock["split_sha256"]
    for folder in folders.values():
        assert meta["locks"][folder.name] == sha256(folder / "locked-selection.json")
    ref = pd.read_csv(root / "methods-comparison.csv").set_index("arm", verify_integrity=True)
    assert (ref.fd_events == lock["evaluation"]).all() and (ref.w1_svd_events == lock["evaluation_after_cuts"]).all()
    keys = [(SCRATCH["label"], SCRATCH["guidance"], SCRATCH["arm"])]
    for i, family in enumerate(TRAINING):
        keys.extend((family, group, spec[2+i]) for group, spec in RUNS.items())
    columns = ["fpd_reduction_pct", *[f"w1_{q}_reduction_pct" for q in DIST],
               *[f"unfold_{q}_median_reduction_pct" for q in UNFOLD]]
    source = ["fd_full_reduction_pct", *[f"w1_{q}_reduction_pct" for q in DIST],
              *[f"svd_{q}_median_reduction_pct" for q in UNFOLD]]
    checks = []
    for family, group, arm in keys:
        row = methods.loc[arm]
        clock = "epoch" if pd.notna(row.epoch) else "policy_step"
        assert row.family == family and row[clock] == ref.loc[arm, clock]
        assert ref.loc[arm, "baseline"] == ("pidm0" if family == "PIDM" else "dgpo0")
        values = row[columns].to_numpy(dtype=float)
        expected = ref.loc[arm, source].to_numpy(dtype=float)
        np.testing.assert_allclose(values, expected, atol=1e-9, rtol=0)
        for metric, value, archived in zip(METRICS, values, expected):
            checks.append([family, group, arm, clock, int(row[clock]), metric, value, archived, round(value, 1)])
    for _, model, arm, _ in RUNS.values():
        np.testing.assert_allclose(bins[f"reduction_{model}_pct"].median(),
                                   methods.loc[arm, f"unfold_{OBS}_median_reduction_pct"], atol=1e-9)
    checks = pd.DataFrame(checks, columns=["training", "guidance", "arm", "clock", "checkpoint",
                                           "metric", "recomputed_pct", "source_pct", "display_pct"])
    idx = pd.MultiIndex.from_tuples([(a,b) for a,b,_ in keys], names=["training", "guidance"])
    table = checks.pivot(index=["training", "guidance"], columns="metric", values="display_pct").loc[idx, METRICS]
    return table.mask(table == 0, 0.0), checks


def load(manuscript=None):
    folders = {key: repo_path(SPLIT[key]) for key in ("reward", "pidm", "scratch")}
    reward, scan, lock = load_rewards(folders["reward"], [(v[2], g) for g, v in RUNS.items()])
    pidm, _ = additional(folders["pidm"], [v[3] for v in RUNS.values()], lock["split_sha256"])
    scratch = scratch_loss(folders["scratch"], lock["split_sha256"])
    methods = pd.concat([reward, pidm, scratch]).set_index("arm", verify_integrity=True)
    digest = sha256(folders["reward"] / "locked-selection.json")
    points = trajectories(scan, lock, digest)
    bins = differential(folders["reward"], lock, digest)
    heatmap, checks = evaluation(methods, folders, lock, bins)
    if manuscript:
        printed = table_from_tex(manuscript)
        checks["manuscript_pct"] = [printed.loc[(r.guidance, r.training), r.metric] if r.training in TRAINING
                                    else np.nan for r in checks.itertuples()]
    return heatmap, points, bins, checks
