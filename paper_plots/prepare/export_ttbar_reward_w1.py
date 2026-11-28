"""Export the ttbar reward-ablation history every 500 policy updates (data/ttbar/reward_history_every500/).

For each arm (DGPO hybrid, classifier only, truth only) and step 0, 500, ..., 3500 this writes, from the runs' own
validation caches (K1, DDIM 20, seed 42, 56,343 MG5 events, 38,385 TT2L physics_keep events):
  * <arm>-<step>-unfolding.csv: native nu2flow RooUnfoldSvd spectra (kreg 7, Hunfold(2), |dphi_ll|/pi);
  * uncertainty.csv: median over the 16 joint bins of 100 [1 - sigma(step)/sigma(pretrained)];
  * distributions-w1.csv: marginal Wasserstein-1 to MC, same definition as the method-comparison scorecard
    (both legs pooled; unbinned 1D W1 for pT, eta and top mass, circular geodesic W1 for phi; top mass uses the
    reconstructed b jet and lepton plus the MC neutrino as reference).
Steps 0, 500, 1500 and 2500 also exist in the earlier reward_history export; there the policy hashes, the binned TV
and the per-bin unfolded uncertainties must reproduce the saved values.

Needs ROOT plus the local ml_pipeline / EveNet-private checkouts, and the caches fetched with
NERSC paths <run>/validation/step-XXXXXX (only ids, truth, physics_keep, candidates):
    python prepare/export_ttbar_reward_w1.py --caches ~/ttbar-caches/reward-ablation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
OLD = HERE / "data/ttbar/reward_history"
OUT = HERE / "data/ttbar/reward_history_every500"
ANALYSIS = Path.home() / "Ztautau/ml_pipeline"
EVE = Path.home() / "EveNet-private"
STATIC = ANALYSIS / "artifacts/ttbar_pair_anchor/top-classifier-comparison-run-01/inputs/pretrain/validation/policy-step-000000"
RUNS = {"nominal": "paper-ttbar-nu8-top-outer-p4-oracle30-refit500-plateau25-1gpu-batch2048-rollout32768-fit32768-k6-epoch115-run-01",
        "classifier": "paper-ttbar-classifier-only-refit500-batch2048-k6-epoch115-run-01",
        "truth": "paper-ttbar-p4-uniform70-winner30-reference500-epoch115-run-02"}
STEPS = tuple(range(0, 4000, 500))
UNFOLD_OBS = ("dphi_ll", "pt_t1", "pt_t2", "pt_tt", "y_tt")
DIST = {"nu_pt": ("predict", "target", "pt", "GeV"), "nu_eta": ("predict", "target", "eta", "1"),
        "nu_phi": ("predict", "target", "phi", "rad"), "top_mass": ("top", "plot_truth_top", "mass", "GeV")}


def histogram(values, edges):
    interior = np.histogram(values, edges)[0]
    return np.r_[(values < edges[0]).sum(), interior, (values > edges[-1]).sum()]


def circular_w1(left, right):
    """Integrate the empirical CDF difference after its optimal constant shift (arXiv:0906.5499)."""
    period = 2 * np.pi
    left, right = (np.sort(np.mod(v.astype(np.float64), period)) for v in (left, right))
    points = np.unique(np.r_[0., left, right, period])
    widths = np.diff(points)
    delta = (np.searchsorted(left, points[:-1], side="right") / len(left)
             - np.searchsorted(right, points[:-1], side="right") / len(right))
    order = np.argsort(delta)
    median = delta[order[np.searchsorted(np.cumsum(widths[order]), period / 2)]]
    return float(np.dot(widths, np.abs(delta - median)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--caches", type=Path, required=True)
    args = ap.parse_args()
    sys.path[:0] = [str(ANALYSIS / "scripts"), str(EVE), str(EVE / "scripts")]
    import ROOT
    ROOT.gROOT.SetBatch(True)
    from compare_ttbar_ablation_nu2flow import read_validation
    from downstreams.nu2flow import distributions
    from downstreams.nu2flow.unfolding import unfold
    from evaluate_ttbar_dgpo_pidm_cache import batch_for_analysis
    from evenet.utilities.validation_cache import analysis_extra_fields
    from scipy.stats import wasserstein_distance

    np.testing.assert_allclose(circular_w1(np.array([-np.pi + .01]), np.array([np.pi - .01])), .02, rtol=1e-12)
    old = json.loads((OLD / "provenance.json").read_text())
    edges = {k: np.asarray(v) for k, v in old["display_binning"].items()}
    old_tv = pd.read_csv(OLD / "distributions-tv.csv").set_index(["arm", "step", "observable"])
    fields = {"ids", "truth", "physics_keep"}
    shared = read_validation(STATIC, fields | analysis_extra_fields())
    mask = shared["physics_keep"].astype(bool)
    assert (len(mask), int(mask.sum())) == (56343, 38385)
    payload = {k: v[mask] for k, v in shared.items() if k.startswith("EXTRA/") or k == "truth"}
    OUT.mkdir(parents=True, exist_ok=True)

    unc_rows, w1_rows, inputs, base, checked = [], [], {}, {}, []
    for arm, run in RUNS.items():
        for step in STEPS:
            root = args.caches / run / "validation" / f"step-{step:06d}"
            ident = json.loads((root / "pool_identity.json").read_text())
            assert (ident["candidates"], ident["ddim_steps"]) == (1, 20), (arm, step)
            key = f"{arm}{step}"
            if key in old["inputs"]:
                assert ident["policy_sha256"] == old["inputs"][key]["identity"]["policy_sha256"], key
            loaded = read_validation(root, fields | {"candidates"})
            for f in fields:
                np.testing.assert_array_equal(loaded[f], shared[f], err_msg=f"{root}/{f}")
            pred = loaded["candidates"]
            assert pred.shape == (len(mask), 1, 2, 3) and np.isfinite(pred).all()
            particles = distributions.process_data([batch_for_analysis(dict(payload, candidates=pred[mask]))],
                                                   "index == index")
            obs = distributions.preprocess(particles)
            for col in ("truth", "reco_truthnu", "reco_prednu"):
                obs[f"dphi_ll_{col}"] = obs[f"dphi_ll_{col}"].abs()
            frame = unfold.main(df=obs)
            frame.to_csv(OUT / f"{arm}-{step}-unfolding.csv", index=False)
            if step == 0:
                base[arm, "frame"] = frame
            old_frame = OLD / f"{arm}-{step}-unfolding.csv"
            if old_frame.is_file() and step:
                np.testing.assert_allclose(frame.to_numpy(float), pd.read_csv(old_frame)[frame.columns].to_numpy(float),
                                           rtol=1e-9, atol=1e-12)
                checked.append(f"{key} unfolding")
            for o in UNFOLD_OBS:
                col = f"{o}_prednu_unfold_error"
                red = 100 * (1 - frame[col].to_numpy() / base[arm, "frame"][col].to_numpy())
                assert len(red) == 16
                unc_rows.append(dict(arm=arm, step=step, observable=o, median=float(statistics.median(red)),
                                     improved=int((red > 0).sum()), baseline="own step0"))
            for o, (pk, rk, var, unit) in DIST.items():
                ref, val = (np.asarray(getattr(particles[k], var)).flatten() for k in (rk, pk))
                h_ref, h_val = histogram(ref, edges[o]), histogram(val, edges[o])
                tv = .5 * np.abs(h_val / h_val.sum() - h_ref / h_ref.sum()).sum()
                w1 = circular_w1(ref, val) if o == "nu_phi" else float(wasserstein_distance(ref, val))
                if step == 0:
                    base[arm, o] = w1
                if (arm, step, o) in old_tv.index:
                    np.testing.assert_allclose(tv, old_tv.loc[(arm, step, o), "model_tv"], rtol=1e-9)
                    checked.append(f"{key} {o} TV")
                w1_rows.append(dict(arm=arm, step=step, observable=o, unit=unit, pretrain_w1=base[arm, o],
                                    model_w1=w1, improvement_pct=100 * (1 - w1 / base[arm, o]), baseline="own step0"))
            inputs[key] = dict(run=run, step=step, identity=ident,
                               candidates_sha256=hashlib.sha256(np.ascontiguousarray(pred).tobytes()).hexdigest())
            print(f"{key}: done", flush=True)

    # every arm starts from the same pretrained draw
    assert len({inputs[f"{a}0"]["candidates_sha256"] for a in RUNS}) == 1
    unc = pd.DataFrame(unc_rows)
    unc[unc.step > 0].to_csv(OUT / "uncertainty.csv", index=False)
    pd.DataFrame(w1_rows).query("step > 0").to_csv(OUT / "distributions-w1.csv", index=False)
    prov = dict(inputs=inputs, steps=list(STEPS), input_events=int(len(mask)), selected_events=int(mask.sum()),
                sampling="raw K1 DDIM20, seed 42 (each run's own validation cache)",
                svd=old["svd"],
                w1="Unbinned 1D W1 (scipy.stats.wasserstein_distance) for nu pT, eta and top mass; circular geodesic "
                   "W1 for nu phi (arXiv:0906.5499). Both legs pooled. Reference: MC neutrino; top mass: reco b + "
                   "lepton with MC neutrino.",
                reproduced_from_reward_history=checked)
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    print(f"reproduced {len(checked)} earlier values")


if __name__ == "__main__":
    main()
