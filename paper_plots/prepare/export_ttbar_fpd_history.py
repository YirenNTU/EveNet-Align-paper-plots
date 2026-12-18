"""Export the FPD of the ttbar DGPO 30/70 hybrid run every 500 policy updates (data/ttbar/fpd_history/).

FPD = the paper's definition (prepare/compute_fpd.py::fpd): squared Gaussian Frechet distance between the six
Cartesian neutrino momentum components (px, py, pz of both neutrinos) of one K1/DDIM20 draw per event and of the
MC neutrinos, on all 56,343 valid MG5 validation events, standardized with the MC mean and standard deviation, full
sample, paired event by event, no 1/N extrapolation.

Uncertainty: paired event bootstrap (one index set per replicate, applied to the MC, the step and step 0); percentile
95% intervals on FPD and on the reduction 100 (1 - FPD_step / FPD_step0). Predictions are fixed, so the interval
covers event sampling only. Floor: FPD between two disjoint random halves of the MC neutrinos (true value 0).

Inputs: the run's validation caches (ids, truth, candidates only), downloaded from
/pscratch/sd/y/yiren/Preference_Optimization/paper/ttbar/<RUN>/validation/step-NNNNNN, and the local matched bundle
(matched-mg5-k1.npz), whose MC neutrinos, event order and step-0 / step-7300 draws every cache is checked against.

    python prepare/export_ttbar_fpd_history.py --caches ~/ttbar-caches/reward-ablation --bundle .../matched-mg5-k1.npz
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
sys.path.insert(0, str(HERE / "prepare"))
from compute_fpd import cartesian, fpd, read_validation  # noqa: E402

OUT = HERE / "data/ttbar/fpd_history"
RUN = "paper-ttbar-nu8-top-outer-p4-oracle30-refit500-plateau25-1gpu-batch2048-rollout32768-fit32768-k6-epoch115-run-01"
REPORTED = 7300           # paper checkpoint; its draw is in the matched bundle, not in an every-500 cache
PAPER_REDUCTION = 45.70097381104258   # data/ttbar/ablation/fpd-full-validation.csv, nominal


def sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--caches", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--stride", type=int, default=500)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--floor-splits", type=int, default=50)
    p.add_argument("--seed", type=int, default=20261218)
    a = p.parse_args()

    raw = np.load(a.bundle)
    order = np.argsort(raw["ids"])
    ids, mc_native = raw["ids"][order], raw["mc"][order]
    root = a.caches / RUN / "validation"
    steps = sorted(int(d.name.split("-")[1]) for d in root.glob("step-*") if (d / "CACHE_COMPLETE.json").exists())
    steps = [s for s in steps if s % a.stride == 0]
    assert steps[0] == 0 and steps == list(range(0, steps[-1] + 1, a.stride)), f"missing steps: {steps}"

    preds, hashes = {}, {}
    for s in steps:
        v = read_validation(root / f"step-{s:06d}")
        assert np.array_equal(v["ids"], ids) and np.array_equal(v["truth"], mc_native), f"step {s}: events differ"
        preds[s] = v["candidates"][:, 0]
        hashes[s] = sha(v["candidates"])
    assert np.array_equal(preds[0], raw["epoch115"][order]), "step 0 is not the bundle's pretrained draw"
    preds[REPORTED] = raw["step7300"][order]
    hashes[REPORTED] = sha(raw["step7300"][order][:, None])

    mc = cartesian(mc_native)
    X = {s: cartesian(x) for s, x in preds.items()}
    n = len(mc)
    rng = np.random.default_rng(a.seed)
    boot_idx = [rng.integers(0, n, n) for _ in range(a.bootstrap)]
    full = {s: fpd(mc, x) for s, x in X.items()}
    boots = {s: np.array([fpd(mc, x, i) for i in boot_idx]) for s, x in X.items()}
    red_full = {s: 100 * (1 - full[s] / full[0]) for s in X}
    assert abs(red_full[REPORTED] - PAPER_REDUCTION) < 1e-9, red_full[REPORTED]

    rows = []
    for s in sorted(X):
        red = 100 * (1 - boots[s] / boots[0])
        rows.append(dict(policy_step=s, every_stride=s % a.stride == 0, reported_checkpoint=s == REPORTED,
                         events=n, fpd=full[s], fpd_ci_low=np.percentile(boots[s], 2.5),
                         fpd_ci_high=np.percentile(boots[s], 97.5), reduction_pct=red_full[s],
                         reduction_ci_low=np.percentile(red, 2.5), reduction_ci_high=np.percentile(red, 97.5),
                         candidates_sha256=hashes[s]))
    half = n // 2
    floor = [fpd(mc[q[:half]], mc[q[half:2 * half]]) for q in (rng.permutation(n) for _ in range(a.floor_splits))]

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "fpd-every500.csv", index=False)
    prov = {
        "run": RUN,
        "remote_validation": f"/pscratch/sd/y/yiren/Preference_Optimization/paper/ttbar/{RUN}/validation",
        "bundle": str(a.bundle), "bundle_sha256": hashlib.sha256(a.bundle.read_bytes()).hexdigest(),
        "definition": "squared Gaussian Frechet distance, 6 Cartesian neutrino components, MC mean/std (ddof=1) "
                      "standardization, full sample, paired, no extrapolation (prepare/compute_fpd.py::fpd)",
        "sampling": "K1, DDIM 20, one candidate per event; 56,343 valid MG5 validation events before TT2L cuts",
        "bootstrap": {"replicates": a.bootstrap, "seed": a.seed, "paired": True, "interval": "percentile 95%"},
        "mc_half_split_floor": {"events_per_half": half, "splits": a.floor_splits, "mean": float(np.mean(floor)),
                                "p2.5": float(np.percentile(floor, 2.5)), "p97.5": float(np.percentile(floor, 97.5))},
        "checks": ["every cache has the bundle's event ids and MC truth",
                   "step 0 equals the bundle's pretrained (epoch 115) draw",
                   f"step {REPORTED} (bundle) reproduces the paper reduction {PAPER_REDUCTION:.4f}%"],
    }
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    show = pd.DataFrame(rows)[["policy_step", "fpd", "reduction_pct", "reduction_ci_low", "reduction_ci_high"]]
    show["fpd"] *= 1e3
    print(show.round(2).to_string(index=False))
    print(f"floor (28k vs 28k) {1e3 * np.mean(floor):.2f}e-3; wrote {OUT}")


if __name__ == "__main__":
    main()
