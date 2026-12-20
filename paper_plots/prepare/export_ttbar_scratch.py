"""Rebuild the TT2L scratch scorecard row from the frozen K1 validation cache."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from compute_fpd import cartesian, fpd, read_validation
from export_ttbar_reward_w1 import circular_w1, DIST, UNFOLD_OBS, STATIC, EVE, ANALYSIS

ABL = Path(__file__).resolve().parents[1] / "data/ttbar/ablation"
BUNDLE = ANALYSIS / "artifacts/ttbar_full_validation_frechet/run-01/matched-mg5-k1.npz"
JETNET = Path.home() / "EveNet-Align/Paper_Figures/ttbar/Unfolded_Uncertainty/ttbar-jetnet-fpd-step7300"


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ABL / "scratch-epoch271")
    parser.add_argument("--jetnet-wheel", type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(ANALYSIS / "scripts"), str(EVE), str(JETNET)]
    from build_fpd import jetnet_fpd, SETTINGS
    import ROOT
    ROOT.gROOT.SetBatch(True)
    from downstreams.nu2flow import distributions
    from downstreams.nu2flow.unfolding import unfold
    from evaluate_ttbar_dgpo_pidm_cache import batch_for_analysis
    from evenet.utilities.validation_cache import analysis_extra_fields

    identity = json.loads((args.cache / "pool_identity.json").read_text())
    assert (identity["batch_size"], identity["candidates"], identity["ddim_steps"], identity["seed"]) == (4096, 1, 20, 42)
    assert identity["selection"] == "min_val_loss" and identity["checkpoint"]["epoch"] == 271
    assert identity["checkpoint"]["sha256"] == "f70ccbcbed9a260406be23ac1b422fd53bf966194974900db0b384fbb0132d58"
    fields = {"ids", "truth", "physics_keep"} | analysis_extra_fields()
    shared = read_validation(STATIC, fields)
    scratch = read_validation(args.cache, fields | {"candidates"})
    for field in fields:
        np.testing.assert_array_equal(scratch[field], shared[field], err_msg=field)
    mask = shared["physics_keep"].astype(bool)
    assert (len(mask), mask.sum()) == (56343, 38385)
    raw = np.load(BUNDLE)
    order = np.argsort(raw["ids"])
    np.testing.assert_array_equal(raw["ids"][order], shared["ids"])
    np.testing.assert_array_equal(raw["mc"][order], shared["truth"])
    assert scratch["candidates"].shape == (len(mask), 1, 2, 3)
    predictions = {"epoch115": raw["epoch115"][order], "scratch": scratch["candidates"][:, 0]}
    hashes = {k: digest(v) for k, v in predictions.items()}
    original = json.loads((ABL / "method-comparison-provenance.json").read_text())
    assert hashes["epoch115"] == original["arms"]["native/dgpo0"]["candidates_sha256"]
    comp = pd.read_csv(ABL / "methods-comparison.csv").query("protocol == 'native' and arm == 'dgpo0'").iloc[0]
    bins = pd.read_csv(ABL / "unfolded-by-bin.csv").query("protocol == 'native' and arm == 'dgpo0'")
    jet = pd.read_csv(ABL / "jetnet-fpd.csv").query("protocol == 'native' and arm == 'dgpo0'").iloc[0]
    extrapolate, jet_info = jetnet_fpd(args.jetnet_wheel)
    mc = cartesian(shared["truth"])
    center, scale = mc.mean(0), np.sqrt(np.cov(mc, rowvar=False).diagonal())
    payload = {k: shared[k][mask] for k in analysis_extra_fields() | {"truth"}}
    spectra, scores, errors = {}, {}, {}
    for arm, pred in predictions.items():
        assert np.isfinite(pred).all() and (pred[mask, :, 0] != 0).all()
        model = cartesian(pred)
        scores[arm] = s = {"fpd_full": fpd(mc, model)}
        s["fpd_6d"], errors[arm] = extrapolate((mc - center) / scale, (model - center) / scale, **SETTINGS)
        batch = batch_for_analysis(dict(payload, candidates=pred[mask, None]))
        particles = distributions.process_data([batch], "index == index")
        for key, (pk, rk, var, _) in DIST.items():
            a, b = (np.asarray(getattr(particles[k], var)).flatten() for k in (rk, pk))
            assert len(a) == len(b) == 2 * mask.sum()
            s["w1_" + key] = (circular_w1 if var == "phi" else wasserstein_distance)(a, b)
            diff = a.astype(float) - b.astype(float)
            s["mae_" + key] = np.abs((diff + np.pi) % (2*np.pi) - np.pi if var == "phi" else diff).mean()
        obs = distributions.preprocess(particles)
        for k in ("truth", "reco_truthnu", "reco_prednu"):
            col = "dphi_ll_" + k
            obs[col] = obs[col].abs()
            assert obs[col].between(0, 1, inclusive="right").all()
        spectra[arm] = unfold.main(df=obs)

    ref, arm = scores["epoch115"], scores["scratch"]
    np.testing.assert_allclose(ref["fpd_full"], comp.fd_full, atol=1e-12, rtol=0)
    np.testing.assert_allclose(ref["fpd_6d"], jet.jetnet_fpd, rtol=1e-7)
    for key in DIST:
        np.testing.assert_allclose(ref["w1_" + key], comp["w1_" + key], rtol=1e-12)
    rows = [dict(metric=k, epoch115=ref[k], scratch=arm[k], reduction_pct=100*(1-arm[k]/ref[k]),
                 events=len(mask) if k.startswith("fpd") else mask.sum()) for k in ref]
    by_bin = []
    for obs in UNFOLD_OBS:
        base, value = (f[obs + "_prednu_unfold_error"].to_numpy() for f in spectra.values())
        original_bins = bins[bins.observable == obs].sort_values(["mass_bin", "observable_bin"])
        np.testing.assert_allclose(base, original_bins.sigma_epoch115, rtol=1e-12)
        assert len(value) == 16 and np.all(np.isfinite(value) & (value > 0))
        gain = 100*(1-value/base)
        rows.append(dict(metric="svd_" + obs, reduction_pct=np.median(gain), events=mask.sum()))
        for i, r in enumerate(gain):
            by_bin.append(dict(observable=obs, mass_bin=i//4, observable_bin=i%4,
                               epoch115_sigma=base[i], scratch_sigma=value[i], reduction_pct=r))
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(by_bin).to_csv(out / "joint-svd-by-bin.csv", index=False)
    provenance = dict(identity=identity, baseline="native/dgpo0", candidates_sha256=hashes,
                      selection="Same IDs, truth, TT2L mask and reconstructed and truth fields as the reference",
                      reference_policy=original["arms"]["native/dgpo0"]["policy_sha256"],
                      jetnet=jet_info, jetnet_settings=SETTINGS, jetnet_fit_se=errors,
                      root_version=ROOT.gROOT.GetVersion(), binning=original["joint_binning"],
                      unfolding=original["svd"], w1=original["w1"], full_fpd=original["fd"])
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
