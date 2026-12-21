"""Compare three independently selected DGPO rewards on one evaluation split."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prepare.ttbar_joint_rank import checked_scan
from figures.common import figsize, repo_path, savefig, sha256, write_outputs
from figures.ttbar_ablation import DIST_OBS, render_scorecard
from styles.style import BASE_COLORS

OBS = ["pt_t1", "pt_t2", "pt_tt", "y_tt", "dphi_ll"]
SCORE = ["pt_t1", "pt_tt", "y_tt", "dphi_ll"]


def medians(bins):
    idx = ["arm", "step", "observable", "mass_bin", "observable_bin"]
    assert not bins.duplicated(idx).any()
    assert bins.mass_bin.isin(range(4)).all() and bins.observable_bin.isin(range(4)).all()
    assert set(bins.observable) == set(OBS)
    assert (bins.groupby(idx[:3]).size() == 16).all()
    assert (bins.groupby(idx[2:]).epoch115_sigma.nunique() == 1).all()
    sig = bins[["epoch115_sigma", "dgpo_sigma"]].to_numpy()
    assert np.isfinite(sig).all() and (sig > 0).all()
    gain = 100 * (1 - bins.dgpo_sigma / bins.epoch115_sigma)
    table = bins.assign(gain=gain).groupby(idx[:3]).gain.median().unstack("observable")[OBS]
    assert table.notna().all().all()
    table["score_pct"] = table[SCORE].mean(axis=1)
    return table


def load(folder, rows):
    lock = json.loads((folder / "locked-selection.json").read_text())
    assert lock["score"] == SCORE and lock["stride"] == 100
    assert lock["selection_sha256"] == sha256(folder / "selection.csv")
    assert [lock[k] for k in ["selection", "evaluation", "selection_after_cuts", "evaluation_after_cuts"]] == [16903,39440,11596,26789]
    scan = medians(pd.read_csv(folder / "selection-bins.csv"))
    saved = pd.read_csv(folder / "selection.csv").set_index(["arm","step"], verify_integrity=True).sort_index()
    scan = checked_scan(saved, scan, lock)
    scores = medians(pd.read_csv(folder / "evaluation-bins.csv"))
    dist = pd.read_csv(folder / "evaluation-distances.csv").set_index("arm", verify_integrity=True)
    assert len(scores) == len(rows) and len(dist) == len(rows)+1 and dist.loc["epoch115","step"] == 0
    table = []
    for arm, label in rows:
        grid = scan.loc[arm]
        assert list(grid.index) == list(range(lock["stride"], lock["last"][arm]+1, lock["stride"]))
        step = int(grid.mean_rank.idxmin())
        assert step == lock["winners"][arm] == dist.loc[arm,"step"]
        actual = scores.loc[(arm,step)]
        row = dict(arm=arm, family="DGPO", method=f"{label} ({step:,})", policy_step=step,
                   selection_score_pct=grid.loc[step,"score_pct"], selection_mean_rank=grid.loc[step,"mean_rank"],
                   selection_fpd=grid.loc[step,"fpd"], evaluation_score_pct=actual.score_pct)
        for col in ["fpd"] + ["w1_"+k for k in DIST_OBS]:
            old, new = dist.loc["epoch115",col], dist.loc[arm,col]
            assert np.isfinite([old,new]).all() and old > 0 and new >= 0
            row[col+"_reduction_pct"] = 100 * (1-new/old)
        row.update({f"unfold_{k}_median_reduction_pct": actual[k] for k in OBS})
        table.append(row)
    return pd.DataFrame(table), scan, lock


def make(cfg, style, out_root, formats):
    folder, dest = repo_path(cfg["data"]), out_root / cfg["out"]
    table, scan, lock = load(folder, cfg["rows"])
    written = render_scorecard(cfg, style, out_root, formats, table, "w1", OBS)
    with style.context():
        fig, ax = plt.subplots(figsize=figsize(cfg["width_mm"], 63), layout="constrained")
        for (arm, label), color, mark in zip(cfg["rows"], ["blue","vermilion","green"], ["o","s","^"]):
            data = scan.loc[arm].score_pct
            best = lock["winners"][arm]
            ax.plot(data.index, data, color=BASE_COLORS[color], marker=mark, ms=3.5, label=label)
            ax.scatter(best, data.loc[best], s=95, marker="*", color=BASE_COLORS[color],
                       edgecolor="black", linewidth=.45, zorder=5)
        ax.axhline(0, color="0.5", lw=.6, ls="--")
        ax.set(xlabel="Policy updates", ylabel="Uncertainty reduction (%)")
        ax.legend(ncol=3, loc="upper right")
        written += savefig(fig, dest, "ttbar-reward-selection-30pct", formats)
        plt.close(fig)
    caption = f"""
**DGPO reward ablation on a retrospective MG5 split.** The three curves show checkpoint selection
on 16,903 events (11,596 after TT2L cuts). Curves show the mean of the four median uncertainty
reductions for leading-top pT, pair pT, pair rapidity and absolute lepton Δφ/π.
Stars minimize the mean of the within-run ranks for lower FPD before cuts and higher
uncertainty reduction after cuts. Earlier checkpoints break ties. Step zero is the reference.
We evaluated every {lock['stride']} updates through {lock['last']['nominal']:,} for hybrid,
{lock['last']['truth']:,} for oracle only and {lock['last']['classifier']:,} for classifier only. The hybrid uses 30% oracle and 70% classifier preference.

Each scorecard row gives the selected policy step and percentage reductions relative to epoch 115
on the remaining 39,440 events. Positive values indicate improvement. FPD uses the six Cartesian
neutrino components standardized by this evaluation sample's MC mean and standard deviation.
W₁ and unfolding use the 26,789 events passing TT2L cuts. W₁ pools both legs, uses circular distance
for φ and compares top mass with reconstructed visible particles plus MC neutrinos.
Each unfolded value is the median of 100 × (1 − σ / σ₁₁₅) over 16 joint bins with ttbar mass.
We use one DDIM20 draw per event, RooUnfoldSvd with kreg 7 and Hunfold(2), and separate responses
on each split. Response MC statistics are excluded. Prior studies evaluated the full sample.
"""
    files = ["selection.csv", "selection-bins.csv", "locked-selection.json",
             "evaluation-distances.csv", "evaluation-bins.csv"]
    write_outputs(dest, tables={"source-table.csv":table, "selection.csv":scan.reset_index()},
                  caption=caption, provenance=dict(inputs={f:sha256(folder/f) for f in files},
                                                  split_sha256=lock["split_sha256"], winners=lock["winners"]))
    return written
