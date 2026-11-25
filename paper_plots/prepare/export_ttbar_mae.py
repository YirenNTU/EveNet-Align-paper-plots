"""Write data/ttbar/ablation/event-mae.csv: per-event mean absolute error of each scorecard arm.

MAE(arm, x) = mean over the 38,385 selected events and both legs of |x_arm - x_MC|, phi difference wrapped to
[-pi, pi); top mass reference = the same reconstructed b jet + lepton with the MC neutrino. The reduction is
100 [1 - MAE(arm) / MAE(matched pretrained draw)], with dgpo0 for DGPO arms and pidm0 for PIDM arms.
Uses the same loaders and native process_data path as the method comparison (build_scores.py), and checks
every arm's predictions against the candidates_sha256 recorded there.

Needs the MyEve environment (torch, vector, awkward) plus the two checkouts:
  python prepare/export_ttbar_mae.py --ml-pipeline /Users/yirenwu/Ztautau/ml_pipeline \
      --evenet /Users/yirenwu/EveNet-private --download DOWNLOAD_DIR
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--ml-pipeline", type=Path, required=True)
p.add_argument("--evenet", type=Path, required=True)
p.add_argument("--download", type=Path, default=None, help="folder made by fetch_ttbar_mae_caches.sh")
p.add_argument("--output", type=Path, default=REPO / "data/ttbar/ablation/event-mae.csv")
args = p.parse_args()
ML, EV = args.ml_pipeline.resolve(), args.evenet.resolve()
sys.path[:0] = [str(ML / "scripts"), str(EV), str(EV / "scripts")]
from compare_ttbar_ablation_nu2flow import read_validation          # noqa: E402
from downstreams.nu2flow import distributions                       # noqa: E402
from evaluate_ttbar_dgpo_pidm_cache import batch_for_analysis       # noqa: E402
from evenet.utilities.validation_cache import analysis_extra_fields # noqa: E402

prov = json.loads((REPO / "data/ttbar/ablation/method-comparison-provenance.json").read_text())["arms"]
BUNDLE = ML / "artifacts/ttbar_full_validation_frechet/run-01/matched-mg5-k1.npz"
STATIC = ML / "artifacts/ttbar_pair_anchor/top-classifier-comparison-run-01/inputs/pretrain/validation/policy-step-000000"
BASELINE = {"nominal": "dgpo0", "classifier": "dgpo0", "truth": "dgpo0",
            "b1": "pidm0", "b2": "pidm0", "velocity": "pidm0", "c2": "pidm0", "c2_common": "pidm0"}

fields = {"ids", "truth", "physics_keep"}
shared = read_validation(STATIC, fields | analysis_extra_fields())
mask = shared["physics_keep"].astype(bool)
assert (len(mask), int(mask.sum())) == (56343, 38385)
payload = {k: v[mask] for k, v in shared.items() if k.startswith("EXTRA/") or k == "truth"}

raw = np.load(BUNDLE)
# the bundle is in numeric event order, the cache reader in sorted-ID order: reorder the bundle by ID
pos = {k: i for i, k in enumerate(raw["ids"].tolist())}
order = np.array([pos[k] for k in shared["ids"].tolist()])
bundle = {k: raw[k][order] for k in ("ids", "mc", "epoch115", "step7300")}
assert np.array_equal(bundle["ids"], shared["ids"]) and np.array_equal(bundle["mc"], shared["truth"])
sources = {"dgpo0": ("npz", "epoch115"), "nominal": ("npz", "step7300")}
if args.download:
    for d in sorted(args.download.iterdir()):
        if (d / "CACHE_COMPLETE.json").exists():
            sources[d.name] = ("cache", d)


def predictions(arm):
    kind, src = sources[arm]
    if kind == "npz":
        pred = bundle[src]
    else:
        loaded = read_validation(src, fields | {"candidates"})
        for f in fields:
            np.testing.assert_array_equal(loaded[f], shared[f], err_msg=f"{src}/{f}")
        assert loaded["candidates"].shape == (len(mask), 1, 2, 3)
        pred = loaded["candidates"][:, 0]
    sha = hashlib.sha256(pred.tobytes()).hexdigest()
    want = prov[f"native/{arm}"]["candidates_sha256"]
    assert sha == want, f"{arm}: predictions differ from the method comparison ({sha} != {want})"
    return pred


def values(pred):
    part = distributions.process_data([batch_for_analysis(dict(payload, candidates=pred[mask, None]))], "index == index")
    out = {}
    for name, (pk, tk, var) in {"nu_pt": ("predict", "target", "pt"), "nu_eta": ("predict", "target", "eta"),
                                "nu_phi": ("predict", "target", "phi"),
                                "top_mass": ("top", "plot_truth_top", "mass")}.items():
        v = np.asarray(getattr(part[pk], var), float).reshape(-1)
        r = np.asarray(getattr(part[tk], var), float).reshape(-1)
        d = v - r
        if var == "phi":
            d = (d + np.pi) % (2 * np.pi) - np.pi
        out[name] = float(np.abs(d).mean())
    return out


mae = {arm: values(predictions(arm)) for arm in sources}
rows = []
for arm, m in mae.items():
    base = BASELINE.get(arm, arm)
    if base not in mae:
        print(f"skip {arm}: baseline {base} not available"); continue
    for o, v in m.items():
        rows.append(dict(arm=arm, baseline=base, observable=o, mae=v, baseline_mae=mae[base][o],
                         reduction_pct=100 * (1 - v / mae[base][o])))
pd.DataFrame(rows).to_csv(args.output, index=False)
print(pd.DataFrame(rows).pivot(index="arm", columns="observable", values="reduction_pct").round(2))
print("wrote", args.output)
