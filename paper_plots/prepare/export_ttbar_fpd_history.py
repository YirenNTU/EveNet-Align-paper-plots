"""Export the FPD of the three ttbar DGPO runs (30/70 hybrid, classifier only, truth only) every 500 policy updates
(data/ttbar/fpd_history/).

FPD = the paper's definition (prepare/compute_fpd.py::fpd): squared Gaussian Frechet distance between the six
Cartesian neutrino momentum components (px, py, pz of both neutrinos) of one K1/DDIM20 draw per event and of the
MC neutrinos, on all 56,343 valid MG5 validation events, standardized with the MC mean and standard deviation, full
sample, paired event by event, no 1/N extrapolation.

All three runs start from the same pretrained draw (step 0), and each run's reported checkpoint (hybrid 7,300,
classifier only 3,000, truth only 3,750) must reproduce the FPD column of the paper table. Optional (--bootstrap N):
paired event-bootstrap 95% intervals on the reduction; off by default, like the paper's other training curves. Floor: FPD between two disjoint random halves of the MC neutrinos (true value 0).

Inputs: the run's validation caches (ids, truth, candidates only), downloaded from
/pscratch/sd/y/yiren/Preference_Optimization/paper/ttbar/<RUN>/validation/step-NNNNNN, and the local matched bundle
(matched-mg5-k1.npz; MC neutrinos, event order, step-0 and hybrid step-7300 draws) and, for truth only at 3,750,
~/ttbar-caches/truth (downloaded by prepare/fetch_ttbar_caches.sh).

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
# arm -> (run folder, reported checkpoint, its validation folder if not an every-500 cache, paper table reduction %)
ARMS = {
    "hybrid": ("paper-ttbar-nu8-top-outer-p4-oracle30-refit500-plateau25-1gpu-batch2048-rollout32768-fit32768-k6-epoch115-run-01",
               7300, "bundle", 45.7),
    "classifier": ("paper-ttbar-classifier-only-refit500-batch2048-k6-epoch115-run-01", 3000, None, 86.2),
    "truth": ("paper-ttbar-p4-uniform70-winner30-reference500-epoch115-run-02", 3750, Path.home() / "ttbar-caches/truth",
              -610.5),
}


def sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--caches", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--stride", type=int, default=500)
    p.add_argument("--bootstrap", type=int, default=0, help="paired event-bootstrap replicates (0 = none)")
    p.add_argument("--floor-splits", type=int, default=50)
    p.add_argument("--seed", type=int, default=20261218)
    a = p.parse_args()

    raw = np.load(a.bundle)
    order = np.argsort(raw["ids"])
    ids, mc_native = raw["ids"][order], raw["mc"][order]
    pretrained = raw["epoch115"][order]
    mc = cartesian(mc_native)
    n = len(mc)
    rng = np.random.default_rng(a.seed)
    boot_idx = [rng.integers(0, n, n) for _ in range(a.bootstrap)]
    base_full = fpd(mc, cartesian(pretrained))
    base_boot = np.array([fpd(mc, cartesian(pretrained), i) for i in boot_idx])

    def check(v, where):
        assert np.array_equal(v["ids"], ids) and np.array_equal(v["truth"], mc_native), f"{where}: events differ"
        return v["candidates"][:, 0]

    rows = []
    for arm, (run, reported, rep_src, paper_red) in ARMS.items():
        root = a.caches / run / "validation"
        steps = sorted(int(d.name.split("-")[1]) for d in root.glob("step-*") if (d / "CACHE_COMPLETE.json").exists())
        steps = [s for s in steps if s % a.stride == 0]
        assert steps == list(range(0, steps[-1] + 1, a.stride)), f"{arm}: missing steps {steps}"
        preds = {s: check(read_validation(root / f"step-{s:06d}"), f"{arm} {s}") for s in steps}
        assert np.array_equal(preds[0], pretrained), f"{arm}: step 0 is not the shared pretrained draw"
        if rep_src == "bundle":
            preds[reported] = raw["step7300"][order]
        elif rep_src is not None:
            preds[reported] = check(read_validation(rep_src), f"{arm} {reported}")
        for s in sorted(preds):
            x = cartesian(preds[s])
            f = fpd(mc, x)
            row = dict(arm=arm, policy_step=s, every_stride=s % a.stride == 0, reported_checkpoint=s == reported,
                       events=n, fpd=f, fpd_ratio=f / base_full, reduction_pct=100 * (1 - f / base_full),
                       candidates_sha256=sha(preds[s]))
            if boot_idx:
                red = 100 * (1 - np.array([fpd(mc, x, i) for i in boot_idx]) / base_boot)
                row.update(reduction_ci_low=np.percentile(red, 2.5), reduction_ci_high=np.percentile(red, 97.5))
            rows.append(row)
        rep = [r for r in rows if r["arm"] == arm and r["reported_checkpoint"]][0]
        assert abs(rep["reduction_pct"] - paper_red) < 0.05, (arm, rep["reduction_pct"], paper_red)
        print(f"{arm}: steps 0-{steps[-1]}, reported {reported} -> {rep['reduction_pct']:.2f}% (paper {paper_red})")

    half = n // 2
    floor = [fpd(mc[q[:half]], mc[q[half:2 * half]]) for q in (rng.permutation(n) for _ in range(a.floor_splits))]
    OUT.mkdir(parents=True, exist_ok=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "fpd-every500.csv", index=False)
    prov = {
        "runs": {arm: dict(run=v[0], reported_step=v[1], paper_reduction_pct=v[3],
                           remote_validation=f"/pscratch/sd/y/yiren/Preference_Optimization/paper/ttbar/{v[0]}/validation")
                 for arm, v in ARMS.items()},
        "bundle": str(a.bundle), "bundle_sha256": hashlib.sha256(a.bundle.read_bytes()).hexdigest(),
        "definition": "squared Gaussian Frechet distance, 6 Cartesian neutrino components, MC mean/std (ddof=1) "
                      "standardization, full sample, paired, no extrapolation (prepare/compute_fpd.py::fpd)",
        "sampling": "K1, DDIM 20, one candidate per event; 56,343 valid MG5 validation events before TT2L cuts",
        "pretrained_fpd": base_full,
        "bootstrap": {"replicates": a.bootstrap, "seed": a.seed, "paired": True} if boot_idx else None,
        "mc_half_split_floor": {"events_per_half": half, "splits": a.floor_splits, "mean": float(np.mean(floor)),
                                "p2.5": float(np.percentile(floor, 2.5)), "p97.5": float(np.percentile(floor, 97.5))},
        "checks": ["every cache has the bundle's event ids and MC truth",
                   "step 0 of every run equals the bundle's pretrained (epoch 115) draw",
                   "each reported checkpoint reproduces the paper table's FPD reduction to 0.05 points"],
    }
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    show = tab.pivot_table(index="policy_step", columns="arm", values="reduction_pct")
    print(show.round(1).to_string())
    print(f"floor (28k vs 28k) {1e3 * np.mean(floor):.2f}e-3; pretrained {1e3 * base_full:.2f}e-3; wrote {OUT}")


if __name__ == "__main__":
    main()
