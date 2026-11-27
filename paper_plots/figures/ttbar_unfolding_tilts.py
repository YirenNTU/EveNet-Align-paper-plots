"""ttbar: does DGPO's unfolded-uncertainty reduction survive when the true m_tt spectrum is distorted?

One panel: median over the 16 joint (m_tt, X) bins of 100 [1 - sigma(DGPO) / sigma(pretrained)] per observable,
one marker per pseudo-data set (unstressed and each m_tt stress). Sigma comes from the Asimov (expected-count)
unfolding of each stress. Bias comparisons are kept in the tables and caption.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.common import figsize, repo_path, savefig, sha256, signed, write_outputs
from styles.style import METHOD_COLORS, METHOD_PRETTY, TTBAR_UNFOLD_SHORT

def load(cfg):
    pb = pd.read_csv(repo_path(cfg["per_bin"]))
    summ = pd.read_csv(repo_path(cfg["summary"]))
    prov = json.loads(repo_path(cfg["provenance"]).read_text())
    base, model = cfg["baseline_branch"], cfg["model_branch"]
    assert prov["baseline"] == base and model in prov["arms"]
    assert (pb.groupby(["scenario", "branch", "observable"]).size() == 16).all()
    if "asimov_sigma" not in pb:                     # run-01 tables: replica-mean sigma
        pb["asimov_sigma"] = pb["mean_sigma"]
    key = ["scenario", "observable", "bin"]
    p, m = pb[pb.branch == base].set_index(key), pb[pb.branch == model].set_index(key)
    per_bin = pd.DataFrame({
        "pretrained_abs_bias_over_sigma": p.asimov_bias.abs() / p.asimov_sigma,
        "dgpo_abs_bias_over_pretrained_sigma": m.asimov_bias.abs() / p.asimov_sigma,
        "pretrained_rel_bias_pct": 100 * p.asimov_bias / p.expected_truth,
        "dgpo_rel_bias_pct": 100 * m.asimov_bias / m.expected_truth,
        "pretrained_sigma": p.asimov_sigma, "dgpo_sigma": m.asimov_sigma,
        "reduction_pct": 100 * (1 - m.asimov_sigma / p.asimov_sigma),
    }).reset_index()
    per_bin["abs_bias_change_over_pretrained_sigma"] = (per_bin.dgpo_abs_bias_over_pretrained_sigma
                                                       - per_bin.pretrained_abs_bias_over_sigma)
    med = per_bin.groupby(["scenario", "observable"]).agg(
        pretrained_median_abs_bias=("pretrained_abs_bias_over_sigma", "median"),
        dgpo_median_abs_bias=("dgpo_abs_bias_over_pretrained_sigma", "median"),
        median_abs_bias_change=("abs_bias_change_over_pretrained_sigma", "median"),
        median_reduction_pct=("reduction_pct", "median")).reset_index()
    s = summ[summ.branch == model].set_index(["scenario", "observable"])
    chk = med.set_index(["scenario", "observable"])
    if "median_asimov_sigma_reduction_vs_pretrain_pct" in s:        # reconcile with the producer
        np.testing.assert_allclose(chk.median_reduction_pct,
                                   s.loc[chk.index, "median_asimov_sigma_reduction_vs_pretrain_pct"], rtol=1e-10)
        np.testing.assert_allclose(chk.median_abs_bias_change,
                                   s.loc[chk.index, "median_abs_asimov_bias_change_over_pretrain_sigma"], atol=1e-12)
    per_bin.attrs['summary'] = summ
    return per_bin, med, prov


SCENARIO_STYLE = {   # fixed order; markers are the redundant encoding for the closest CVD pair
    "none": dict(color="#000000", marker="o", open=True),
    "m_tt_tilt_up15": dict(color="#E69F00", marker="s"),
    "m_tt_linear": dict(color="#E69F00", marker="s"),
    "m_tt_tilt_down15": dict(color="#D55E00", marker="D"),
    "m_tt_tilt_up30": dict(color="#CC79A7", marker="v"),
    "m_tt_exp_soft": dict(color="#009E73", marker="^"),
    "m_tt_quadratic": dict(color="#56B4E9", marker="P"),
    "m_tt_bump": dict(color="#009E73", marker="^"),
}
EXP_B = np.log(1 / 0.8) / 650.0


def shape(scenario: str, m: np.ndarray) -> np.ndarray:
    """Sampling weight relative to 650 GeV; same definitions as stress_ttbar_unfolding_bias.py."""
    u = np.clip((m - 650.0) / 350.0, -1, 1)
    w = {
        "none": lambda: np.ones_like(m),
        "m_tt_linear": lambda: 1 + 0.15 * u,
        "m_tt_tilt_up15": lambda: 1 + 0.15 * u,
        "m_tt_tilt_down15": lambda: 1 - 0.15 * u,
        "m_tt_tilt_up30": lambda: 1 + 0.30 * u,
        "m_tt_exp_soft": lambda: np.exp(-EXP_B * (m - 350.0)) / np.exp(-EXP_B * 300.0),
        "m_tt_quadratic": lambda: 1 + 0.30 * u ** 2,
        "m_tt_bump": lambda: 1 + 0.5 * np.exp(-0.5 * ((m - 600.0) / 50.0) ** 2),
    }[scenario]()
    return w


def make(cfg, style, out_root, formats):
    per_bin, med, prov = load(cfg)
    stresses, obs = cfg["stresses"], cfg["observables"]
    order = ["none", *stresses]
    out = out_root / cfg["out"]
    y = np.arange(len(obs))
    offs = dict(zip(order, np.linspace(-0.27, 0.27, len(order))))
    mgrid = np.linspace(250, 1250, 300)
    wmin = min(shape(s, mgrid).min() for s in order); wmax = max(shape(s, mgrid).max() for s in order)
    with style.context():
        fig = plt.figure(figsize=figsize(cfg["width_mm"], cfg["height_mm"]))
        ax = fig.add_axes([0.155, 0.2, 0.47, 0.75])
        for i in y:
            ax.axhline(i, color="0.92", lw=0.5, zorder=0)
            if i:
                ax.axhline(i - 0.5, color="0.82", lw=0.4, zorder=0)
        for sc in order:
            d = med[med.scenario == sc].set_index("observable").loc[obs]
            st_ = SCENARIO_STYLE[sc]
            ax.scatter(d.median_reduction_pct, y + offs[sc], marker=st_["marker"], s=11, linewidth=0.7, zorder=3,
                       facecolor="none" if st_.get("open") else st_["color"], edgecolor=st_["color"])
        ax.set_yticks(y, [TTBAR_UNFOLD_SHORT[o] for o in obs])
        ax.set_ylim(len(obs) - 0.5, -0.5)
        ax.set_xlim(0, np.ceil(med.median_reduction_pct.max() + 0.5))
        ax.set_xlabel("Median reduction of unfolded\nuncertainty vs pretrained (%)")
        ax.tick_params(axis="y", length=0)

        # key: marker, the m_tt sampling weight it stands for, and a short name
        fig.text(0.655, 0.965, r"Pseudo-data, $m_{t\bar t}$ weight", ha="left", va="top", fontsize=style.base_font_size * 0.9)
        n = len(order); top, step = 0.875, 0.118
        for k, sc in enumerate(order):
            yc = top - k * step
            st_ = SCENARIO_STYLE[sc]
            mk = fig.add_axes([0.655, yc - 0.03, 0.04, 0.06]); mk.set_axis_off()
            mk.scatter([0], [0], marker=st_["marker"], s=14, linewidth=0.7,
                       facecolor="none" if st_.get("open") else st_["color"], edgecolor=st_["color"])
            mk.set_xlim(-1, 1); mk.set_ylim(-1, 1)
            sp = fig.add_axes([0.70, yc - 0.035, 0.11, 0.07])
            sp.plot(mgrid, shape(sc, mgrid), color="black", lw=0.8)
            sp.axhline(1, color="0.8", lw=0.4, zorder=0)
            sp.set_xlim(250, 1250); sp.set_ylim(wmin - 0.05, wmax + 0.05)
            sp.set_xticks([]); sp.set_yticks([])
            for side in ("top", "right"):
                sp.spines[side].set_visible(False)
            sp.spines["left"].set_linewidth(0.4); sp.spines["bottom"].set_linewidth(0.4)
            fig.text(0.825, yc, cfg["key_labels"][sc], ha="left", va="center", fontsize=style.base_font_size * 0.9)
        fig.text(0.70, top - (n - 1) * step - 0.075, r"250–1250 GeV", ha="left", va="top",
                 fontsize=style.base_font_size * 0.8, color="0.35")
        written = savefig(fig, out, cfg["stem"], formats)
        plt.close(fig)

    summ = per_bin.attrs["summary"]
    st = med[med.scenario.isin(stresses)]
    sb = per_bin[per_bin.scenario.isin(stresses)]
    chg = sb.abs_bias_change_over_pretrained_sigma
    unstressed = med[med.scenario == "none"].set_index("observable").median_reduction_pct
    shift = (st.median_reduction_pct - st.observable.map(unstressed)).abs().max()
    sm = summ[summ.scenario.isin(stresses)]
    pre, dg, mc = (sm[sm.branch == b] for b in ("pretrain", "step7300", "mc_nu"))
    rep_red = (dg.set_index(["scenario", "observable"]).median_sigma_reduction_vs_pretrain_pct
               - dg.set_index(["scenario", "observable"]).median_asimov_sigma_reduction_vs_pretrain_pct).abs().max()
    cov = summ[summ.branch.isin(["pretrain", "step7300"])]
    cov_s, cov_u = cov[cov.scenario != "none"].mean_coverage_1sigma, cov[cov.scenario == "none"].mean_coverage_1sigma
    caption = f"""
# ttbar unfolded-uncertainty reduction under m_tt stresses

Question: does DGPO's reduction of the unfolded uncertainty survive when the true m_tt spectrum differs from the
response sample, and does it come with a larger unfolding bias?

## Paper caption (stands alone; one takeaway)

DGPO's reduction of the unfolded uncertainty survives distortions of the true $m_{{t\\bar t}}$ spectrum, without a
larger unfolding bias. Each marker is the median over the 16 joint ($m_{{t\\bar t}}$, X) bins of the per-bin reduction
$1-\\sigma_{{\\rm DGPO}}/\\sigma_{{\\rm pretrained}}$ for the observable X on the left, where $\\sigma$ is the statistical
uncertainty of the unfolded counts. Pseudo-data are the validation events resampled with a weight on the true
$m_{{t\\bar t}}$ (key, 250-1250 GeV: unstressed; linear tilts toward higher mass by 15% and 30% and toward lower mass by
15%; an exponential softening; a quadratic tilt that raises both tails) and are unfolded with the unstressed
response. The median reduction moves by at most {shift:.2f} percentage points from its unstressed value. In the same
pseudo-data DGPO changes the absolute bias of any bin by at most {chg.abs().max():.2f} $\\sigma_{{\\rm pretrained}}$ (medians
{signed(st.median_abs_bias_change.min(), 3)} to {signed(st.median_abs_bias_change.max(), 3)}). The bias itself is present for both models and, at a similar or larger size, for
MC-truth neutrinos: {pre.median_abs_asimov_bias_over_sigma.min():.1f}-{pre.median_abs_asimov_bias_over_sigma.max():.1f} $\\sigma$ at the median and up to {sb.pretrained_rel_bias_pct.abs().max():.0f}% of the true count, mostly in the
$m_{{t\\bar t}}>800$ GeV row. The response is held fixed and shares events with the pseudo-data, so this tests the
bias toward the response spectrum, not independent-sample closure; the reductions carry no interval.

## Details for the methods / appendix (not for the caption)

- Sample: {prov['events']:,} selected MG5 ttbar validation events. DGPO = policy step 7,300; pretrained = matched
  epoch-115 draw (raw K = 1, DDIM 20). X = leading/subleading top pT, ttbar pT, ttbar rapidity, |Delta phi_ll|/pi.
- Unfolding: native nu2flow RooUnfoldSvd, original 4x4 (m_tt, X) bins, kreg = 7, Hunfold(2) covariance-propagated
  statistical uncertainty of the measured counts; response-MC statistics not included.
- Stress weights, u = clip((m_tt - 650 GeV)/350 GeV, -1, 1): {"; ".join(f"{cfg['key_labels'][k]}: {prov.get('scenario_definitions', {}).get(k, k)}" for k in stresses)}.
- Plotted values use the expected (Asimov) stressed counts. {prov['replicas']:,} resampled replicas per stress (events
  drawn with replacement, frequency proportional to the weight) give the same median reductions to within
  {rep_red:.3f} percentage points; their median |bias| changes span {signed(dg.median_abs_bias_change_over_pretrain_sigma.min(), 3)} to {signed(dg.median_abs_bias_change_over_pretrain_sigma.max(), 3)} sigma_pretrained,
  consistent with the expected-count values within replica noise.
- Bias size: largest single bin {sb.pretrained_abs_bias_over_sigma.max():.1f} sigma_pretrained (pretrained). MC-truth-neutrino median |bias| is
  {mc.median_abs_asimov_bias_over_sigma.min():.2f}-{mc.median_abs_asimov_bias_over_sigma.max():.2f} of its own sigma. kreg was not varied, so attributing the bias to regularization is
  an inference, consistent with the SVD prior being the response truth.
- Mean 1-sigma coverage of the replicas: {cov_u.min():.2f}-{cov_u.max():.2f} unstressed and {cov_s.min():.2f}-{cov_s.max():.2f} under stress, against 0.68;
  pretrained and DGPO agree.
- With the response fixed, sigma changes only through the stressed counts, so a stable sigma ratio is largely expected;
  the bias comparison is the stronger part of this test.
"""
    write_outputs(out, tables={"source-table.csv": med, "per-bin.csv": per_bin}, caption=caption, provenance={
        "inputs": {cfg[k]: sha256(repo_path(cfg[k])) for k in ("per_bin", "summary", "provenance")},
        "producer": "ml_pipeline/scripts/stress_ttbar_unfolding_bias.py",
        "producer_run": prov,
        "command": "python plot.py --only ttbar_unfolding_tilts --output ../Paper_Figures",
    })
    return written
