"""Freeze the plotted numbers of the Z->tautau pull and linearity tests in data/ztautau/validation.

    python prepare/export_tau_validation.py VALIDATION_DIR STUDY_DIR

VALIDATION_DIR holds the calibrated tables (ztautau_validation_7500), STUDY_DIR the pseudo-experiments (iii_c_3sigma).
Nothing is refitted.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures.common import repo_path, sha256  # noqa: E402

frozen, study = Path(sys.argv[1]), Path(sys.argv[2])
new, old = frozen / "paper_style/data", frozen / "data"
out = repo_path("data/ztautau/validation")
out.mkdir(parents=True, exist_ok=True)
sigma = pd.read_csv(old / "asimov.csv").query("method == 'EveNet287'").set_index("poi").archive_sigma
order = {k: i for i, k in enumerate(sigma.index)}
truth = np.load(study / "truth.npz")["t"]
expected = pd.read_parquet(study / "expectation.parquet").set_index(["state", "poi", "method"])["scan"]

p = pd.read_csv(old / "scan_points.csv")
nominal = p.poi.map({k: truth[0, j] for k, j in order.items()})
p["expected_shift"] = (expected.loc[list(zip(p.state, p.poi, p.method))].to_numpy() - nominal) / p.poi.map(sigma)
p["role"] = np.where(p.calibration, "calibration", "test")
p["toys"] = np.where(p.state > 0, 200, np.where(p.calibration, 1000, 5000))
points = p.rename(columns=dict(step="requested_shift", x="true_shift", raw="toy_shift", sem="toy_se"))[
    "poi method role requested_shift true_shift toys toy_shift toy_se expected_shift".split()]

lines = pd.read_csv(new / "lines.csv")[["poi", "method", "offset", "slope", "slope_mc_se"]]
v = pd.read_csv(new / "validation.csv")
coverage = {("uncalibrated", r.method, r.poi): r.coverage for r in pd.read_csv(old / "nominal.csv").query("mode == 'scan'").itertuples()}
coverage |= {("calibrated", r.method, r.poi): r.coverage for r in pd.read_csv(new / "pulls_calibrated.csv").itertuples()}
v["coverage"] = [coverage[k] for k in zip(v.version, v.method, v.poi)]
pulls = v["version method poi mean mean_toy mean_mc mean_se width width_se coverage".split()].rename(
    columns=dict(mean_toy="mean_se_toy", mean_mc="mean_se_mc"))
g, slope = pd.read_csv(new / "precision.csv"), lines.pivot(index="poi", columns="method", values="slope")
precision = pd.DataFrame(dict(
    poi=g.poi, sigma_ref=g.poi.map(sigma), sd_evenet=g.equiv_E * g.poi.map(slope.EveNet287),
    sd_dgpo=g.equiv_D * g.poi.map(slope.DGPO7500), reduction_raw=g.raw, reduction_calibrated=g.adjusted,
    se_toy=g.se_toy, se_mc=g.se_mc, se=g.se))

tables = {"linearity-points.csv": points, "calibration.csv": lines, "pulls.csv": pulls,
          "pull-histograms.csv": pd.read_csv(new / "pull_histograms.csv"), "precision.csv": precision}
for name, d in tables.items():
    d.to_csv(out / name, index=False)
inputs = [study / n for n in ("toys.parquet", "expectation.parquet", "truth.npz", "mc_est.npy")]
(out / "provenance.json").write_text(json.dumps(dict(
    checkpoints=dict(EveNet287="EveNet f.t., epoch 287", DGPO7500="DGPO with combined reward, 7,500 updates"),
    held_out_events=625055, nominal_toys=5000, calibration_nominal_toys=1000, shifted_toys=200, toy_seed=652735,
    pull_histogram=dict(low=-4, high=4, bins=32),
    study_inputs_sha256={f.name: sha256(f) for f in inputs},
    table_sha256={n: sha256(out / n) for n in tables}), indent=1) + "\n")
