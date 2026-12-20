"""Exercise selection integrity with synthetic bins and no event-level evaluation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fetch_ttbar_split import inspect_remote, RUNS
from export_ttbar_method_split import inventory, ARMS
from config import FIGURES
from figures.common import repo_path, sha256
from figures.ttbar_method_split import additional, scratch_loss
from figures.ttbar_reward_ablation import load


def test_incomplete_grid(tmp_path):
    (tmp_path/'c2.json').write_text(json.dumps([{'clock':i} for i in [10,20,40,50,60,70]]))
    with pytest.raises(ValueError,match='Missing scheduled'):
        inventory(tmp_path,'c2')


def test_minimal_download(tmp_path):
    root=tmp_path/'paper/ttbar'/RUNS['b1']/'validation/epoch-001'
    part='cache/validation/event'
    (root/part).mkdir(parents=True)
    (root/'CACHE_COMPLETE.json').write_text(json.dumps({'parts':[part]}))
    fields={k:k+'.npy' for k in ['ids','truth','physics_keep','candidates','unused']}
    (root/part/'part.json').write_text(json.dumps(dict(fields=fields)))
    rows=inspect_remote(tmp_path,RUNS,'','',['b1'])['b1']
    assert rows[0]['clock']==1 and not any('unused' in f for f in rows[0]['files'])


def test_current_scorecards_and_clocks():
    assert "scratch" not in ARMS
    cfg = FIGURES["ttbar_ablation"]
    for name in ("reward","pidm","scratch"):
        assert cfg[name] == FIGURES["ttbar_method_split"][name]
    assert FIGURES["ttbar_reward_ablation_full"]["data"] == FIGURES["ttbar_reward_ablation"]["data"] == cfg["reward"]
    reward,_,lock = load(repo_path(cfg["reward"]),FIGURES["ttbar_reward_ablation"]["rows"])
    pidm,_ = additional(repo_path(cfg["pidm"]),ARMS,lock["split_sha256"])
    scratch = scratch_loss(repo_path(cfg["scratch"]),lock["split_sha256"])
    assert reward.policy_step.tolist()==[4800,2900,1300]
    assert pidm.epoch.iloc[0]==21 and pidm.policy_step.iloc[1:].tolist()==[50,20]
    assert scratch.epoch.item()==296
    combined = pd.concat([scratch,reward,pidm],ignore_index=True).set_index("arm")
    assert len(combined)==7 and pd.isna(combined.loc["scratch","selection_score_pct"])
    frozen = repo_path("data/ttbar/ablation")
    table = pd.read_csv(frozen/"methods-comparison.csv").set_index("arm").loc[combined.index]
    assert (table.fd_events==39440).all() and (table.w1_svd_events==26789).all()
    np.testing.assert_allclose(table.fd_full_reduction_pct,combined.fpd_reduction_pct,atol=1e-8)
    for col in ["nu_pt","nu_eta","nu_phi","top_mass"]:
        name = "w1_"+col+"_reduction_pct"
        np.testing.assert_allclose(table[name],combined[name],atol=1e-8)
    for obs in ["pt_t1","pt_t2","pt_tt","y_tt","dphi_ll"]:
        np.testing.assert_allclose(table["svd_"+obs+"_median_reduction_pct"],
                                   combined["unfold_"+obs+"_median_reduction_pct"],atol=1e-9)


def test_split_panels():
    root = repo_path("data/ttbar")
    lock = root/"ablation/reward-split-30-70/locked-selection.json"
    for group in ["history","fpd_history","group_size","reward_history_every100",
                  "distributions","unfolding_bins","unfolding_stress","unfolding_tilts"]:
        prov = json.loads((root/group/"provenance.json").read_text())
        assert prov["selection_lock_sha256"]==sha256(lock)
        assert prov["split_sha256"]==json.loads(lock.read_text())["split_sha256"]
        if "history" in group or group=="group_size":
            assert (prov["subset"],prov["selected_events"])==("selection",11596)
        else:
            assert (prov["subset"],prov["selected_events"],prov["best_step"])==("evaluation",26789,4800)
    tab=pd.read_csv(root/"fpd_history/fpd-every100.csv")
    assert tab[tab.reported_checkpoint].set_index("arm").policy_step.to_dict()==dict(hybrid=4800,truth=2900,classifier=1300)
    source=pd.read_csv(root/"unfolding_bins/source-table.csv")
    locked=pd.read_csv(root/"ablation/reward-split-30-70/evaluation-bins.csv").query("arm=='nominal'")
    assert len(source)==len(locked)==80
    np.testing.assert_allclose(source.sort_values(["observable","bin"]).sigma_dgpo,
                               locked.sort_values(["observable","mass_bin","observable_bin"]).dgpo_sigma,rtol=1e-12)


def test_joint_ranks_and_breaking_ties():
    from ttbar_joint_rank import rank_candidates
    table = pd.DataFrame({'arm':['a','a','a','b'], 'step':[30,20,10,10],
                          'score_pct':[3.,2.,1.,20.], 'fpd':[.3,.2,.1,99.]})
    ranks, winners = rank_candidates(table)
    assert ranks.mean_rank.tolist() == [2,2,2,1]
    assert winners == {'a':10, 'b':10}
    table.loc[0,'fpd'] = .2
    assert rank_candidates(table)[0].rank_fpd.tolist() == [2.5,2.5,1,1]
    with pytest.raises(ValueError):
        rank_candidates(table.assign(step=0))


def test_current_ranks_and_history():
    root = repo_path("data/ttbar")
    d = root/'ablation/reward-split-30-70'
    p = root/'ablation/pidm-split-30-70'
    _, scan, lock = load(d, FIGURES['ttbar_reward_ablation']['rows'])
    _, pidm = additional(p, ARMS, lock['split_sha256'])
    assert len(scan) == 168 and len(pidm) == 50
    c2 = pidm.loc['c2']
    assert c2.index[c2.joint_rank==1].tolist() == [20,30,60,70]
    fpd = pd.read_csv(root/'fpd_history/fpd-every100.csv').replace({'arm':{'hybrid':'nominal'}})
    fpd = fpd[fpd.policy_step>0].rename(columns={'policy_step':'step'}).set_index(['arm','step']).sort_index()
    assert scan.index.equals(fpd.index)
    np.testing.assert_allclose(scan.fpd, fpd.fpd, atol=1e-12, rtol=0)
    for k in ['ttbar_distributions','ttbar_history','ttbar_unfolding_bins']:
        assert FIGURES[k]['dgpo_step'] == lock['winners']['nominal']
    for k in ['ttbar_unfolding_stress','ttbar_unfolding_tilts']:
        assert FIGURES[k]['model_branch'] == f"step{lock['winners']['nominal']}"


def test_evaluation_tables_match_locked_scores():
    root = repo_path("data/ttbar/ablation")
    table = pd.read_csv(root/'methods-comparison.csv').set_index('arm')
    fpd = pd.read_csv(root/'fpd-full-validation.csv').set_index('arm')
    w1 = pd.read_csv(root/'w1-marginals.csv').set_index(['arm','observable'])
    comparison = json.loads((root/'method-comparison-provenance.json').read_text())
    for name, digest in comparison['locks'].items():
        folder = root/name
        assert sha256(folder/'locked-selection.json') == digest
        rows = pd.read_csv(folder/'evaluation-distances.csv').replace({'arm':{'epoch115':'dgpo0'}})
        for row in rows.itertuples():
            t = table.loc[row.arm]
            assert row.step == (t.epoch if pd.isna(t.policy_step) else t.policy_step)
            assert row.fpd == pytest.approx(fpd.loc[row.arm,'fpd_full'], abs=1e-12)
            assert row.fpd == pytest.approx(t.fd_full, abs=1e-12)
            for k in ('nu_pt','nu_eta','nu_phi','top_mass'):
                assert getattr(row,'w1_'+k) == pytest.approx(w1.loc[(row.arm,k),'W1'], abs=1e-12)
