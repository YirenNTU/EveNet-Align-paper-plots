"""Full-sample FPD with paired event bootstrap intervals and the MC finite-sample floor, for every scorecard arm.

FPD here = squared Gaussian Frechet distance between the six Cartesian neutrino momentum components
(px, py, pz of both neutrinos) of the model and of the MC neutrinos, on all 56,343 valid MG5 events, after
centering and scaling every component with the MC sample mean and standard deviation (ddof=1). This is the
scorecard's `fd_full` definition; the script checks that it reproduces the saved values.

Uncertainty: paired event bootstrap. Each replicate draws one set of event indices (with replacement) and applies
it to the MC neutrinos, the arm and its matched pretrained draw, then recomputes the MC scaling, both FPDs and the
reduction 100 (1 - FPD_arm / FPD_pretrained). Percentile 95% intervals. The predictions are held fixed (one saved
draw per event), so the interval covers event sampling only, not a new diffusion draw or a retraining.

Floor: FPD between two disjoint random halves of the MC neutrinos (true value 0), averaged over random splits; it
measures how much FPD finite sampling alone produces at half the sample size.

Inputs: the local matched bundle (pretrained DGPO draw, DGPO 30/70 hybrid step 7300) and the caches downloaded by
prepare/fetch_ttbar_caches.sh. Each arm is checked against the hashes recorded in the comparison provenance.

  python prepare/compute_fpd.py --bundle .../matched-mg5-k1.npz --download ~/ttbar-caches [--bootstrap 2000]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import sqrtm

REPO = Path(__file__).resolve().parents[1]
ABL = REPO / "data/ttbar/ablation"
# arm -> (matched pretrained arm, policy step)
ARMS = {"dgpo0": ("dgpo0", 0), "pidm0": ("pidm0", 0), "nominal": ("dgpo0", 7300), "classifier": ("dgpo0", 3050),
        "truth": ("dgpo0", 3750), "b1": ("pidm0", 3182), "c2": ("pidm0", 60), "c2_common": ("pidm0", 38),
        "velocity": ("pidm0", 38), "velocity60": ("pidm0", 60)}


def read_validation(folder, fields=("ids", "truth", "candidates")):
    """Same reader as ml_pipeline scripts/compare_ttbar_ablation_nu2flow.py::read_validation (sorted-ID order)."""
    complete = json.loads((folder / "CACHE_COMPLETE.json").read_text())
    parts = [n for n in complete["parts"] if n.startswith("cache/validation/")]
    assert parts and len(parts) == len(set(parts)), folder
    chunks = []
    for name in parts:
        meta = json.loads((folder / name / "part.json").read_text())
        assert meta["role"] == "validation"
        chunk = {k: np.load(folder / name / meta["fields"][k], allow_pickle=False) for k in fields}
        assert all(len(x) == meta["events"] for x in chunk.values())
        chunks.append(chunk)
    a = {k: np.concatenate([c[k] for c in chunks]) for k in fields}
    assert len(a["ids"]) == len(set(a["ids"].tolist()))
    o = np.argsort(a["ids"])
    return {k: v[o] for k, v in a.items()}


def cartesian(native):
    """(n, 2, 3) native (log1p pt/GeV, eta, phi) -> (n, 6) px, py, pz of both neutrinos in GeV."""
    pt = np.expm1(native[..., 0].astype(np.float64))
    eta, phi = native[..., 1].astype(np.float64), native[..., 2].astype(np.float64)
    return np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], -1).reshape(len(native), 6)


def frechet(a, b):
    m = a.mean(0) - b.mean(0)
    c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    return float(m @ m + np.trace(c1 + c2 - 2 * sqrtm(c1 @ c2).real))


def fpd(mc, model, idx=None):
    if idx is not None:
        mc, model = mc[idx], model[idx]
    mu, sd = mc.mean(0), mc.std(0, ddof=1)
    return frechet((mc - mu) / sd, (model - mu) / sd)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--download", type=Path, default=None)
    p.add_argument("--scratch", type=Path, help="Optional epoch-271 scratch validation cache")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--floor-splits", type=int, default=50)
    p.add_argument("--seed", type=int, default=20261125)
    p.add_argument("--output", type=Path, default=ABL / "fpd-full-bootstrap.csv")
    args = p.parse_args()

    prov = json.loads((ABL / "method-comparison-provenance.json").read_text())["arms"]
    v60 = json.loads((ABL / "classifier-pidm-step60/provenance.json").read_text())["cache_download_sha256"]
    saved = pd.read_csv(ABL / "jetnet-fpd.csv").query("protocol == 'native'").set_index("arm")["fd_full"]

    raw = np.load(args.bundle)
    order = np.argsort(raw["ids"])                       # match read_validation's sorted-ID order
    ids, mc_native = raw["ids"][order], raw["mc"][order]
    preds = {"dgpo0": raw["epoch115"][order], "nominal": raw["step7300"][order]}
    if args.download:
        for arm in ARMS:
            d = args.download / arm
            if not (d / "CACHE_COMPLETE.json").exists():
                continue
            if not (d / "REMOTE_SOURCE.txt").exists():   # written by fetch_ttbar_caches.sh after the copy ends
                print(f"skip {arm}: download not finished (no REMOTE_SOURCE.txt)")
                continue
            if arm == "velocity60":   # no candidates hash recorded: check the downloaded files themselves
                for rel, sha in v60.items():
                    if rel.startswith("classifier-pidm/") and (d / rel.split("/", 1)[1]).exists():
                        got = hashlib.sha256((d / rel.split("/", 1)[1]).read_bytes()).hexdigest()
                        assert got == sha, f"velocity60 {rel} differs from the step-60 study download"
            v = read_validation(d)
            assert np.array_equal(v["ids"], ids) and np.array_equal(v["truth"], mc_native), f"{arm}: events differ"
            preds[arm] = v["candidates"][:, 0]
    arms = dict(ARMS)
    if args.scratch:
        scratch = read_validation(args.scratch)
        np.testing.assert_array_equal(scratch["ids"], ids)
        np.testing.assert_array_equal(scratch["truth"], mc_native)
        preds["scratch"] = scratch["candidates"][:, 0]
        meta = json.loads((ABL / "scratch-epoch271/provenance.json").read_text())
        assert hashlib.sha256(preds["scratch"].tobytes()).hexdigest() == meta["candidates_sha256"]["scratch"]
        arms["scratch"] = ("dgpo0", None)
        saved.loc["scratch"] = pd.read_csv(ABL / "scratch-epoch271/metrics.csv").set_index("metric").loc["fpd_full", "scratch"]
    for arm, pred in preds.items():
        if f"native/{arm}" in prov:
            sha = hashlib.sha256(np.ascontiguousarray(pred).tobytes()).hexdigest()
            assert sha == prov[f"native/{arm}"]["candidates_sha256"], f"{arm}: not the comparison's predictions"

    mc = cartesian(mc_native)
    X = {a: cartesian(v) for a, v in preds.items()}
    n = len(mc)
    rng = np.random.default_rng(args.seed)
    boot_idx = [rng.integers(0, n, n) for _ in range(args.bootstrap)]
    full = {a: fpd(mc, x) for a, x in X.items()}
    boots = {a: np.array([fpd(mc, x, i) for i in boot_idx]) for a, x in X.items()}

    rows = []
    for a in [a for a in arms if a in X]:
        base, step = arms[a]
        if a in saved.index:
            assert abs(full[a] - saved[a]) < 1e-12, f"{a}: {full[a]} != saved fd_full {saved[a]}"
        r = dict(arm=a, baseline=base, policy_step=step, events=n, fpd=full[a],
                 fpd_ci_low=np.percentile(boots[a], 2.5), fpd_ci_high=np.percentile(boots[a], 97.5))
        if base in X and base != a:
            red = 100 * (1 - boots[a] / boots[base])
            r.update(reduction_pct=100 * (1 - full[a] / full[base]),
                     reduction_ci_low=np.percentile(red, 2.5), reduction_ci_high=np.percentile(red, 97.5))
        rows.append(r)
    # finite-sample floor from disjoint MC halves (same distribution, true FPD = 0)
    half = n // 2
    floor = []
    for _ in range(args.floor_splits):
        perm = rng.permutation(n)
        floor.append(fpd(mc[perm[:half]], mc[perm[half:2 * half]]))
    rows.append(dict(arm="mc_half_split_floor", baseline="", policy_step=-1, events=half, fpd=float(np.mean(floor)),
                     fpd_ci_low=np.percentile(floor, 2.5), fpd_ci_high=np.percentile(floor, 97.5)))
    out = pd.DataFrame(rows)
    out.attrs = {}
    out.to_csv(args.output, index=False)
    show = out.copy()
    for c in ("fpd", "fpd_ci_low", "fpd_ci_high"):
        show[c] = show[c] * 1e3
    print("FPD in units of 1e-3:")
    print(show.round(2).to_string(index=False))
    print("wrote", args.output, f"({args.bootstrap} bootstrap replicates, seed {args.seed})")


if __name__ == "__main__":
    main()
