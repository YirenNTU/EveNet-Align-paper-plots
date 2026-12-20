"""ttbar: which training method improves distribution agreement and unfolded uncertainty?

Heatmap scorecard (same form as Paper_Figures/ttbar/Unfolded_Uncertainty/all_methods_comparison). Every cell is a
percentage reduction relative to that arm's matched pretrained (epoch-115) draw; positive = better.
Columns: FPD | per-observable MAE (or W1) for neutrino pT, eta, phi and top mass | median unfolded-uncertainty
reduction for the five joint (m_tt, X) observables.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from figures.common import figsize, signed, repo_path, savefig, sha256, write_outputs
from styles.style import (METHOD_PRETTY, SCORE_MID, SCORE_NEG, SCORE_POS, TTBAR_DIST_SHORT, TTBAR_UNFOLD_SHORT)

DIST_OBS = ["nu_pt", "nu_eta", "nu_phi", "top_mass"]
CMAP = LinearSegmentedColormap.from_list("score", [SCORE_NEG, SCORE_MID, SCORE_POS])


def unfolding_medians(per_bin: pd.DataFrame, arm: str, observables) -> dict:
    """Median over the 16 bins of the per-bin reduction (recomputed from the saved sigmas)."""
    t = per_bin[(per_bin.protocol == "native") & (per_bin.arm == arm)]
    out = {}
    for o in observables:
        r = t[t.observable == o]
        assert len(r) == 16, (arm, o, len(r))
        red = 100.0 * (1.0 - r.sigma_model / r.sigma_epoch115)
        np.testing.assert_allclose(red, r.reduction_pct, atol=1e-9)
        out[o] = float(np.median(red))
    return out


def distribution_metric(cfg, arms, extra_w1):
    """Return ('mae'|'w1', {arm: {obs: reduction_pct}}). MAE needs data/ttbar/ablation/event-mae.csv."""
    want = cfg["distribution_metric"]
    mae_path = repo_path(cfg["mae"])
    mae = pd.read_csv(mae_path) if mae_path.exists() else None
    if mae is not None:
        for arm, spec in cfg.get("extra_arms", {}).items():
            if arm in arms and arm not in set(mae.arm):
                m = pd.read_csv(repo_path(spec["folder"]) / "metrics.csv")
                m = m[m.metric.str.startswith("mae_")].copy()
                if set(m.metric) == {"mae_" + o for o in DIST_OBS}:
                    mae = pd.concat([mae, m.assign(arm=arm, observable=m.metric.str[4:])])
    have_mae = mae is not None and set(arms) <= set(mae.arm)
    if want == "mae" and not have_mae:
        raise SystemExit(f"distribution_metric='mae' but {cfg['mae']} lacks arms; run prepare/export_ttbar_mae.py")
    metric = "mae" if (want == "mae" or (want == "auto" and have_mae)) else "w1"
    if metric == "mae":
        return metric, {a: {o: float(mae[(mae.arm == a) & (mae.observable == o)].reduction_pct.iloc[0])
                            for o in DIST_OBS} for a in arms}
    if want == "auto":
        print("  ttbar_ablation: event-mae.csv incomplete -> using unbinned W1 for the per-observable columns")
    m = pd.read_csv(repo_path(cfg["data"])).query("protocol == 'native'").set_index("arm")
    return metric, {a: (extra_w1[a] if a in extra_w1 else {o: float(m.loc[a, f"w1_{o}_reduction_pct"]) for o in DIST_OBS})
                    for a in arms}


def load_extra_arm(cfg, arm, spec, comp, per_bin, jet):
    """An arm evaluated after the method comparison (own folder: metrics.csv + joint-svd-by-bin.csv).
    Checks that its epoch-115 reference reproduces the matched reference FPD, W1 and per-bin sigmas."""
    folder = repo_path(spec["folder"])
    met = pd.read_csv(folder / "metrics.csv").set_index("metric")
    base = spec["baseline"]
    column = spec.get("column", "step60")
    if "epoch" in spec:
        source = json.loads((folder / "provenance.json").read_text())
        assert source["identity"]["checkpoint"]["epoch"] == spec["epoch"]
        assert source["baseline"] == f"native/{base}"
        fpd_rows = met.index.str.startswith("fpd_")
        assert (met.loc[fpd_rows, "events"] == 56343).all() and (met.loc[~fpd_rows, "events"] == 38385).all()
    np.testing.assert_allclose(met.loc["fpd_6d", "epoch115"], jet.loc[base, "jetnet_fpd"], rtol=1e-8)
    fpd, fpd_red = float(met.loc["fpd_6d", column]), float(met.loc["fpd_6d", "reduction_pct"])
    np.testing.assert_allclose(fpd_red, 100 * (1 - fpd / met.loc["fpd_6d", "epoch115"]), atol=1e-9)
    # W1: same reference distances as the assigned epoch-115 draw
    w1 = {}
    for o in DIST_OBS:
        np.testing.assert_allclose(met.loc[f"w1_{o}", "epoch115"], comp.loc[base, f"w1_{o}"], rtol=1e-12)
        w1[o] = float(met.loc[f"w1_{o}", "reduction_pct"])
        np.testing.assert_allclose(w1[o], 100 * (1 - met.loc[f"w1_{o}", column] / met.loc[f"w1_{o}", "epoch115"]), atol=1e-9)
    # SVD: recompute per-bin reductions; reference sigmas identical to the matched reference sigmas
    jb = pd.read_csv(folder / "joint-svd-by-bin.csv")
    ref = per_bin[(per_bin.protocol == "native") & (per_bin.arm == spec["reference_arm"])]
    key = ["observable", "mass_bin", "observable_bin"]
    matched = jb.set_index(key, verify_integrity=True).epoch115_sigma.sort_index()
    baseline = ref.set_index(key, verify_integrity=True).sigma_epoch115.sort_index()
    pd.testing.assert_index_equal(matched.index, baseline.index)
    np.testing.assert_allclose(matched, baseline, rtol=1e-12)
    med = {}
    for o in cfg["unfold_observables"]:
        r = jb[jb.observable == o]
        assert len(r) == 16
        red = 100 * (1 - r[column + "_sigma"] / r.epoch115_sigma)
        np.testing.assert_allclose(red, r.reduction_pct, atol=1e-9)
        med[o] = float(np.median(red))
        np.testing.assert_allclose(med[o], met.loc[f"svd_{o}", "reduction_pct"], atol=1e-9)
    if cfg["fpd"] == "full" and "epoch" in spec:
        fpd = float(met.loc["fpd_full", column])
        fpd_red = float(met.loc["fpd_full", "reduction_pct"])
        np.testing.assert_allclose(met.loc["fpd_full", "epoch115"], comp.loc[base, "fd_full"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(fpd_red, 100 * (1 - fpd / comp.loc[base, "fd_full"]), atol=1e-8)
    clock = {"epoch": spec["epoch"], "policy_step": pd.NA} if "epoch" in spec else {"policy_step": spec["policy_step"]}
    return dict(**clock, baseline=base, fpd=fpd, fpd_reduction_pct=fpd_red), w1, med


def make(cfg, style, out_root, formats):
    comp = pd.read_csv(repo_path(cfg["data"])).query("protocol == 'native'").set_index("arm")
    per_bin = pd.read_csv(repo_path(cfg["per_bin"]))
    jet = pd.read_csv(repo_path(cfg["jetnet_fpd"])).query("protocol == 'native'").set_index("arm")
    extra = cfg.get("extra_arms", {})
    arms = [a for a, _ in cfg["rows"]]
    loaded = {a: load_extra_arm(cfg, a, extra[a], comp, per_bin, jet) for a in arms if a in extra}
    full = None
    if cfg["fpd"] == "full":   # full-sample FPD + paired bootstrap from prepare/compute_fpd.py
        path = repo_path(cfg["fpd_full"])
        full = None
        if path.exists():
            full = pd.read_csv(path)
            if "protocol" in full:
                full = full[full.protocol == "native"]
            if "fpd" not in full and "fpd_full" in full:      # table format with baseline columns
                full = full.rename(columns={"fpd_full": "fpd"})
                np.testing.assert_allclose(full.reduction_pct, 100 * (1 - full.fpd / full.baseline_fpd_full), atol=1e-9)
            full = full.set_index("arm")
        # Standalone supervised results carry their own full-sample FPD.
        if full is not None and "reduction_ci_low" not in full:
            for a in loaded:
                if a not in full.index and "epoch" in extra[a]:
                    head = loaded[a][0]
                    full.loc[a, ["fpd", "reduction_pct", "baseline_arm"]] = (
                        head["fpd"], head["fpd_reduction_pct"], head["baseline"])
        missing = sorted(set(arms) - set(full.index)) if full is not None else arms
        if missing:
            raise SystemExit(f"fpd: 'full' needs {cfg['fpd_full']} for {missing}; run prepare/compute_fpd.py "
                             "after prepare/fetch_ttbar_caches.sh, or use fpd: 'jetnet'")
        for a in loaded:
            if "baseline_arm" in full:
                assert full.loc[a, "baseline_arm"] == loaded[a][0]["baseline"], a
            if "epoch" in extra[a]:
                np.testing.assert_allclose(full.loc[a, "fpd"], loaded[a][0]["fpd"], rtol=0, atol=1e-12)
            loaded[a][0].update(fpd=float(full.loc[a, "fpd"]), fpd_reduction_pct=float(full.loc[a, "reduction_pct"]))
    metric, dist = distribution_metric(cfg, arms, {a: v[1] for a, v in loaded.items()})
    uobs = cfg["unfold_observables"]

    rows = []
    for arm, method in cfg["rows"]:
        if arm in loaded:
            head, _, med = loaded[arm]
        else:
            med = unfolding_medians(per_bin, arm, uobs)
            for o in uobs:   # reconcile with the saved summary table
                assert abs(med[o] - comp.loc[arm, f"svd_{o}_median_reduction_pct"]) < 1e-9, (arm, o)
            if cfg["fpd"] == "jetnet":
                f, fb = jet.loc[arm, "jetnet_fpd"], jet.loc[comp.loc[arm, "baseline"], "jetnet_fpd"]
                np.testing.assert_allclose(jet.loc[arm, "jetnet_fpd_reduction_pct"], 100 * (1 - f / fb), atol=1e-9)
                fpd, fpd_red = float(f), float(jet.loc[arm, "jetnet_fpd_reduction_pct"])
            else:
                fpd, fpd_red = float(full.loc[arm, "fpd"]), float(full.loc[arm, "reduction_pct"])
                assert abs(fpd - comp.loc[arm, "fd_full"]) < 1e-12, arm   # same definition as the comparison
            head = dict(policy_step=int(comp.loc[arm, "policy_step"]), baseline=comp.loc[arm, "baseline"],
                        fpd=fpd, fpd_reduction_pct=fpd_red)
        if full is not None and "reduction_ci_low" in full:
            head.update({k: float(full.loc[arm, k]) for k in
                         ("fpd_ci_low", "fpd_ci_high", "reduction_ci_low", "reduction_ci_high")})
        rows.append(dict(arm=arm, method=METHOD_PRETTY[method], family=method.split("_")[0].upper(), **head,
                         **{f"{metric}_{o}_reduction_pct": dist[arm][o] for o in DIST_OBS},
                         **{f"unfold_{o}_median_reduction_pct": med[o] for o in uobs}))
    tab = pd.DataFrame(rows)
    if "epoch" in tab:
        tab = tab.astype({"epoch": "Int64", "policy_step": "Int64"})
        tab.insert(3, "policy_step", tab.pop("policy_step"))

    cols = (["fpd_reduction_pct"] + [f"{metric}_{o}_reduction_pct" for o in DIST_OBS]
            + [f"unfold_{o}_median_reduction_pct" for o in uobs])
    group_of = ["distribution"] * (1 + len(DIST_OBS)) + ["unfolding"] * len(uobs)
    headers = ["FPD"] + [TTBAR_DIST_SHORT[o] for o in DIST_OBS] + [TTBAR_UNFOLD_SHORT[o] for o in uobs]
    vals = tab[cols].to_numpy(float)

    # x positions with small gaps between the three column blocks
    gap = 0.25
    xs = np.array([0.0] + [1 + gap + i for i in range(len(DIST_OBS))]
                  + [1 + 2 * gap + len(DIST_OBS) + i for i in range(len(uobs))])
    nfam = tab.family.tolist()
    ys, y = [], 0.0
    for i, f in enumerate(nfam):
        if i and f != nfam[i - 1]:
            y += gap
        ys.append(y); y += 1
    ys = np.array(ys)

    with style.context():
        fig, ax = plt.subplots(figsize=figsize(cfg["width_mm"], cfg["height_mm"]), layout="constrained")
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v, cap = vals[i, j], cfg["color_cap"][group_of[j]]
                c = CMAP(0.5 + 0.5 * np.clip(v / cap, -1, 1))
                ax.add_patch(plt.Rectangle((xs[j], ys[i]), 1, 1, facecolor=c, edgecolor="white", lw=1.0))
                strong = abs(v) / cap > 0.6
                ax.text(xs[j] + 0.5, ys[i] + 0.5, signed(v, 1),
                        ha="center", va="center", color="white" if strong else "#222222")
        ax.set_xlim(xs[0] - 0.02, xs[-1] + 1.02)
        ax.set_ylim(ys[-1] + 1.02, -1.6)
        for j, h in enumerate(headers):
            ax.text(xs[j] + 0.5, -0.12, h, ha="center", va="bottom")
        block_titles = [("", 0, 1),
                        ("Distribution MAE" if metric == "mae" else r"Distribution $W_1$", 1, 1 + len(DIST_OBS)),
                        (r"Unfolded uncertainty (joint with $m_{t\bar{t}}$)", 1 + len(DIST_OBS), len(cols))]
        for title, a, b in block_titles:
            if title:
                ax.text((xs[a] + xs[b - 1] + 1) / 2, -0.85, title, ha="center", va="bottom", fontweight="bold")
                ax.plot([xs[a] + 0.05, xs[b - 1] + 0.95], [-0.78, -0.78], color="#555555", lw=0.6)
        ax.set_yticks(ys + 0.5, tab.method)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        written = savefig(fig, out_root / cfg["out"], cfg.get("stem", "ttbar-method-comparison-scorecard"), formats)
        plt.close(fig)

    steps = ", ".join(f"{r.method} {r.policy_step:,}" for r in tab.itertuples() if pd.notna(r.policy_step))
    scratch = ""
    if "scratch" in arms:
        epoch = extra["scratch"]["epoch"]
        scratch = (f"Supervised diffusion from scratch uses epoch {epoch}, selected by minimum validation loss "
                   "on the same MG5 sample. It shares the DGPO epoch-115 reference. ")

    dist_text = ("event-wise mean absolute error with φ differences wrapped to [−π, π)" if metric == "mae" else
                 "unbinned Wasserstein-1 distance with circular distance for φ")
    if cfg["fpd"] == "jetnet":
        fpd_text = ("Fréchet physics distance (JetNet 0.2.5 extrapolation to infinite sample size: 20 resamples at "
                    "ten sizes from 20,000 to 50,000, fixed MC standardization)")
    else:
        fpd_text = "full-sample squared Gaussian Fréchet distance"
        notes = []
        if "reduction_ci_low" in full:
            notes.append("95% paired event-bootstrap intervals on the reductions are in source-table.csv")
        if "mc_half_split_floor" in full.index:
            fl = full.loc["mc_half_split_floor"]
            notes.append(f"two disjoint halves of the MC sample already give {fl.fpd * 1e3:.1f}×10⁻³ at "
                         f"{int(fl.events):,} events, so FPD differences of order 10⁻³ are not resolved")
        if notes:
            fpd_text += " (" + "; ".join(notes) + ")"
    pidm = ""
    if "pidm0" in tab.baseline.values:
        pidm = ("PIDM uses 2,048-event reference chunks. PIDM p4 only uses λ = 0.01. "
                "PIDM classifier only combines Min-SNR velocity loss and classifier BCE (0.01). "
                "PIDM hybrid adds the p4 term (0.01). ")
    caption = f"""
**Question.** Which training method improves distribution agreement and unfolded uncertainty?

**Caption.** Each cell gives the percentage reduction relative to the matched epoch-115 prediction.
Positive values indicate closer agreement with MC or lower unfolded uncertainty.
FPD uses the {fpd_text} of the six MC-standardized neutrino Cartesian momentum components on 56,343 events.
The distribution columns report {dist_text} on the 38,385 events passing the original TT2L selection,
pooling both legs. The reference uses MC neutrinos and, for top mass, the same reconstructed b jets and leptons.
Unfolded uncertainty is the median of 100 [1 − σ(method)/σ(pretrained)] across the
16 joint ($m_{{t\\bar t}}$, X) bins for each observable. We use native nu2flow RooUnfoldSvd with kreg = 7,
Hunfold(2) and absolute wrapped |Δφ_ℓℓ|/π.
{scratch}DGPO uses 4,096-event reference chunks. {pidm}Post-training endpoints in policy steps are {steps}.
Training budgets differ. Each method uses one K = 1, DDIM20 draw per event. The same-sample SVD errors
exclude response-MC statistics. Differences are descriptive. Color saturates at
±{cfg['color_cap']['distribution']:.0f}% for distributions and ±{cfg['color_cap']['unfolding']:.0f}% for unfolding.
"""
    inputs = {cfg["data"]: sha256(repo_path(cfg["data"])), cfg["per_bin"]: sha256(repo_path(cfg["per_bin"])),
              cfg["jetnet_fpd"]: sha256(repo_path(cfg["jetnet_fpd"]))}
    if full is not None:
        inputs[cfg["fpd_full"]] = sha256(repo_path(cfg["fpd_full"]))
    for a in loaded:
        for f in ("metrics.csv", "joint-svd-by-bin.csv", "provenance.json"):
            path = f"{extra[a]['folder']}/{f}"
            inputs[path] = sha256(repo_path(path))
    if metric == "mae":
        inputs[cfg["mae"]] = sha256(repo_path(cfg["mae"]))
    write_outputs(out_root / cfg["out"], tables={"source-table.csv": tab}, caption=caption,
                  provenance={"inputs": inputs, "distribution_metric": metric, "fpd": cfg["fpd"]})
    return written
