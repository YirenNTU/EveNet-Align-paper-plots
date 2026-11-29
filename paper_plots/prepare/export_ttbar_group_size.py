"""Export per-bin unfolded uncertainties for the ttbar group-size study, K = 3 vs K = 6, every 500 policy updates
(data/ttbar/group_size/per-bin.csv).

The two runs differ only in the group size K (2,048 events per update, same epoch-115 start, same refit schedule).
Each step is read from the run's own validation cache (K1, DDIM 20, seed 42, 38,385 TT2L events) and unfolded with
native nu2flow RooUnfoldSvd (kreg 7, Hunfold(2), |dphi_ll|/pi). Reduction is per bin against the shared step-0 draw.
Checks: K3 and K6 step 0 are the same draw; archived per-bin spectra from EveNet-private/artifacts/ttbar_k3_p6_unfolding
and its matched-trend.csv medians are reproduced; K6 at steps in reward_history_every500 match those spectra.

    python prepare/export_ttbar_group_size.py --caches ~/ttbar-caches/reward-ablation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "data/ttbar/group_size"
REWARD = HERE / "data/ttbar/reward_history_every500"
STUDY = Path.home() / "EveNet-private/artifacts/ttbar_k3_p6_unfolding"
ANALYSIS = Path.home() / "Ztautau/ml_pipeline"
EVE = Path.home() / "EveNet-private"
STATIC = ANALYSIS / "artifacts/ttbar_pair_anchor/top-classifier-comparison-run-01/inputs/pretrain/validation/policy-step-000000"
RUNS = {"k3": "paper-ttbar-group-size-k3-batch2048-p6-oracle30-refit500-1gpu-epoch115-run-01",
        "k6": "paper-ttbar-nu8-top-outer-p4-oracle30-refit500-plateau25-1gpu-batch2048-rollout32768-fit32768-k6-epoch115-run-01"}
STEPS = tuple(range(0, 6001, 500))
OBS = ("pt_t1", "pt_t2", "pt_tt", "y_tt", "dphi_ll")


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

    fields = {"ids", "truth", "physics_keep"}
    shared = read_validation(STATIC, fields | analysis_extra_fields())
    mask = shared["physics_keep"].astype(bool)
    assert (len(mask), int(mask.sum())) == (56343, 38385)
    payload = {k: v[mask] for k, v in shared.items() if k.startswith("EXTRA/") or k == "truth"}
    study_prov = json.loads((STUDY / "trend-through-006000/provenance.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)

    frames, inputs, checked = {}, {}, []
    for arm, run in RUNS.items():
        for step in STEPS:
            root = args.caches / run / "validation" / f"step-{step:06d}"
            ident = json.loads((root / "pool_identity.json").read_text())
            assert (ident["candidates"], ident["ddim_steps"]) == (1, 20), (arm, step)
            assert ident["policy_sha256"] == study_prov["source_cache_policies"][arm][str(step)], (arm, step)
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
            frames[arm, step] = unfold.main(df=obs)
            inputs[f"{arm}{step}"] = dict(run=run, step=step, policy_sha256=ident["policy_sha256"],
                                          candidates_sha256=hashlib.sha256(np.ascontiguousarray(pred).tobytes()).hexdigest())
            print(f"{arm} {step}: done", flush=True)

    assert inputs["k30"]["candidates_sha256"] == inputs["k60"]["candidates_sha256"], "step-0 draws differ"
    # archived per-bin spectra of the K3/K6 study
    for d in sorted(STUDY.glob("step-*")):
        step = int(d.name.split("-")[1])
        for arm in RUNS:
            f = d / f"{arm}-unfolding.csv"
            if step in STEPS and f.is_file():
                a = pd.read_csv(f)
                cols = [f"{o}_prednu_unfold_error" for o in OBS]
                np.testing.assert_allclose(frames[arm, step][cols], a[cols], rtol=1e-9)
                checked.append(f"{arm}{step} archived spectra")
    # K6 spectra already exported for the reward-ablation figure
    for step in STEPS:
        f = REWARD / f"nominal-{step}-unfolding.csv"
        if f.is_file():
            cols = [f"{o}_prednu_unfold_error" for o in OBS]
            np.testing.assert_allclose(frames["k6", step][cols], pd.read_csv(f)[cols], rtol=1e-9)
            checked.append(f"k6{step} reward_history_every500")

    rows = []
    for (arm, step), fr in frames.items():
        for o in OBS:
            col = f"{o}_prednu_unfold_error"
            sig, ref = fr[col].to_numpy(), frames[arm, 0][col].to_numpy()
            assert len(sig) == 16 and np.all(np.isfinite(sig) & (sig > 0))
            for b in range(16):
                rows.append(dict(arm=arm, step=step, observable=o, bin=b, mtt_bin=b // 4, observable_bin=b % 4,
                                 sigma=sig[b], baseline_sigma=ref[b], reduction_pct=100 * (1 - sig[b] / ref[b])))
    pb = pd.DataFrame(rows)
    # medians must reproduce the study's matched trend
    trend = pd.read_csv(STUDY / "trend-through-006000/matched-trend.csv")
    med = pb.groupby(["arm", "step", "observable"]).reduction_pct.median().unstack("arm").reset_index()
    chk = med.merge(trend, on=["step", "observable"])
    assert len(chk) == len(STEPS) * len(OBS)
    np.testing.assert_allclose(chk.k3, chk.k3_gain_vs_pretrain_pct, atol=1e-9)
    np.testing.assert_allclose(chk.k6, chk.k6_gain_vs_pretrain_pct, atol=1e-9)
    checked.append(f"{len(chk)} matched-trend medians per arm")
    pb.to_csv(OUT / "per-bin.csv", index=False)
    timing = json.loads((STUDY / "step-006000/policy-update-timing.json").read_text())["windows"]["matched_steady_state"]
    prov = dict(inputs=inputs, steps=list(STEPS), selected_events=int(mask.sum()),
                sampling="raw K1 DDIM20, seed 42 (each run's own validation cache)",
                svd="native RooUnfoldSvd kreg=7 Hunfold(2), original 4x4 bins, absolute dilepton dphi/pi",
                difference="group size K only (K3 also runs six training timesteps per pass instead of three; "
                           "execution detail); 2,048 events per update in both",
                policy_update_seconds={a: timing["statistics"][a]["mean_seconds_per_update"] for a in RUNS},
                timing_window="steps 5900-5999, one A100-SXM4-80GB, policy update only",
                checks=checked)
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    print("checks:", *checked, sep="\n  ")


if __name__ == "__main__":
    main()
