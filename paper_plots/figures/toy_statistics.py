"""Toy v9 precision and calibration from the saved pseudo-experiments."""
import json

import numpy as np
import pandas as pd

from figures.common import repo_path
from figures.toy_coverage import NOMINAL


def check_table(cfg):
    """Reconcile the manuscript values against the correct response samples."""
    def read(key):
        return json.loads(repo_path(cfg[key]).read_text())

    tab = pd.read_csv(repo_path(cfg["metrics"])).set_index("arm", verify_integrity=True)
    evaluation = read("evaluation")
    assert cfg["nominal_xi"] == evaluation["truth"]["xi"]
    distances = read("wasserstein")["w1"]
    summary = read("summary")["models"]
    keys = cfg["coverage"]["coverage_key"]
    baseline = summary[keys["pretrained"]]["sigma_asimov"]
    for arm, key in keys.items():
        run = key if arm in ("target", "pretrained") else f"{key}:{cfg['step']}"
        row = tab.loc[arm]
        sigma = summary[key]["sigma_asimov"]
        assert row.width == round(evaluation["models"][run]["lambda"], 2), arm
        assert row.sigma_xi == round(sigma, 4), arm
        assert row.delta_sigma_pct == round(100 * (sigma / baseline - 1), 1), arm
        if arm == "target":
            assert pd.isna(row.w1_milli)  # The two-sample floor is not a model distance.
        else:
            assert row.w1_milli == round(distances[run] * 1000, 1), arm
    return summary


def diagnostics(cfg):
    coverage = cfg["coverage"]
    summary = check_table(cfg)
    rng = np.random.default_rng(cfg["bootstrap"]["seed"])
    rows, paths = [], []
    for arm in coverage["rows"]:
        key = coverage["coverage_key"][arm]
        path = repo_path(coverage["data_dir"]) / f"fresh-coverage-step{cfg['step']}-{key}.json"
        paths.append(path)
        data = json.loads(path.read_text())
        n = data["n_pe"]
        assert data["step"] == cfg["step"] and n > 1
        # Check that one linear estimator per model explains the counts at every injection.
        # These weights are for validation only. All estimates below come from the saved toys.
        first = data["models"][key][str(coverage["xis"][0])]
        weights = np.linalg.lstsq(first["counts"], first["xi_hat"], rcond=None)[0]
        half = 2 * np.sqrt(NOMINAL * (1 - NOMINAL) / n)
        for xi in coverage["xis"]:
            record = data["models"][key][str(xi)]
            estimate, stat, resp = (np.asarray(record[k]) for k in ("xi_hat", "sigma_stat", "sigma_resp"))
            assert all(a.shape == (n,) and np.isfinite(a).all() for a in (estimate, stat, resp))
            assert (stat > 0).all() and (resp >= 0).all()
            counts = np.asarray(record["counts"])
            assert counts.shape == (n, len(weights)) and (counts.sum(axis=1) == data["n_data"]).all()
            np.testing.assert_allclose(counts @ weights, estimate, rtol=0, atol=1e-10)
            gradient = weights - estimate[:, None] / data["n_data"]
            np.testing.assert_allclose(np.sqrt((counts * gradient**2).sum(axis=1)), stat, rtol=0, atol=1e-10)
            total = np.hypot(stat, resp)
            residual = estimate - xi  # The injected value, not the finite-bin moment.
            pull = residual / total
            spread = estimate.std(ddof=1)
            width = pull.std(ddof=1)
            hits = np.count_nonzero(np.abs(residual) <= total)
            fraction = hits / n
            np.testing.assert_allclose(
                [estimate.mean(), spread, stat.mean(), resp.mean(), fraction],
                [record[k] for k in ("mean_xi_hat", "spread", "mean_sigma_stat", "mean_sigma_resp", "cov_tot_true")],
                rtol=0, atol=1e-12, err_msg=f"{key} at xi={xi}")
            # Resample complete pseudo-experiments, keeping each estimate with its own uncertainty.
            index = rng.integers(n, size=(cfg["bootstrap"]["draws"], n))
            rows.append(dict(
                arm=arm, model=key, method=cfg["labels"][arm], xi_true=xi, n_pe=n,
                n_data=data["n_data"], n_panel=data["n_panel"], mean_xi_hat=estimate.mean(),
                sigma_asimov=summary[key]["sigma_asimov"] if xi == cfg["nominal_xi"] else np.nan,
                sigma_empirical=spread, sigma_empirical_se=estimate[index].std(axis=1, ddof=1).std(ddof=1),
                mean_sigma_stat=stat.mean(), mean_sigma_resp=resp.mean(), mean_sigma_total=total.mean(),
                bias=residual.mean(), bias_se=spread / np.sqrt(n),
                pull_mean=pull.mean(), pull_mean_se=width / np.sqrt(n),
                pull_width=width, pull_width_se=pull[index].std(axis=1, ddof=1).std(ddof=1),
                hits=hits, coverage=fraction, coverage_se=np.sqrt(fraction * (1 - fraction) / n),
                coverage_low=NOMINAL - half, coverage_high=NOMINAL + half,
                inside_band=abs(fraction - NOMINAL) <= half))
    return pd.DataFrame(rows), paths
