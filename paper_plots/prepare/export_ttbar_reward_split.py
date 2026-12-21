"""Recompute the retrospective 30/70 DGPO reward study from saved K1 predictions.

Requires the analysis checkout, MyEve with ROOT/RooUnfold, and validation caches.
No event IDs are published. The split CSV digest matches the initial hybrid study.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from ttbar_joint_rank import RULE, rank_candidates
from compute_fpd import cartesian, fpd, read_validation
from export_ttbar_reward_w1 import ANALYSIS, DIST, EVE, HERE, RUNS, STATIC, circular_w1

SCORE = ['pt_t1', 'pt_tt', 'y_tt', 'dphi_ll']
OBS = ['pt_t1', 'pt_t2', 'pt_tt', 'y_tt', 'dphi_ll']
STRIDE = 100
LAST = {'nominal': 8400, 'truth': 4600, 'classifier': 3800}
SPLIT_SHA = 'f88c91ef91bd5a11887abf3fb56d3cdfdfc73a876fcf094b3b1e7f2fb793fc94'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def split(shared):
    ids, part = shared['ids'], shared['partition']
    select = part == 0
    keep = shared['physics_keep'].astype(bool)
    assert len(ids) == 56343 and select.sum() == 11236
    rest = sorted(np.flatnonzero(~select), key=lambda i: sha(f'ttbar-holdout-v1:42:{ids[i]}'.encode()))
    select[rest[:16903-int(select.sum())]] = True
    rows = pd.DataFrame(dict(id=ids, partition=part, physics_keep=keep,
                             split=np.where(select, 'selection', 'evaluation')))
    assert sha(rows.to_csv(index=False, lineterminator='\n').encode()) == SPLIT_SHA
    assert (select.sum(), (select & keep).sum(), (~select & keep).sum()) == (16903,11596,26789)
    return select, keep


def read_draw(root, arm, step, shared, hashes):
    path = root / RUNS[arm] / 'validation' / f'step-{step:06d}'
    info = json.loads((path/'pool_identity.json').read_text())
    cfg = json.loads((path/'cache_manifest.json').read_text())['experiment']
    assert Path(cfg['output']).parts[-3:] == path.parts[-3:] and cfg['seed'] == 42
    assert (info['candidates'],info['ddim_steps'],info['validation_only']) == (1,20,True)
    a = read_validation(path)
    for k in ('ids','truth'):
        np.testing.assert_array_equal(a[k],shared[k])
    pred = a['candidates']
    assert pred.shape == (56343,1,2,3) and np.isfinite(pred).all()
    digest = sha(pred.tobytes())
    key = ('hybrid' if arm == 'nominal' else arm, step)
    assert hashes.loc[key,'candidates_sha256'] == digest
    return pred, dict(step=step, arm=arm, policy_sha256=info['policy_sha256'], candidates_sha256=digest)


def particles(shared, pred, mask):
    from downstreams.nu2flow import distributions
    from evaluate_ttbar_dgpo_pidm_cache import batch_for_analysis
    data = {k:v[mask] for k,v in shared.items() if k == 'truth' or k.startswith('EXTRA/')}
    batch = batch_for_analysis(dict(data,candidates=pred[mask]))
    source = distributions.process_data([batch], 'index == index')
    assert len(source['predict']) == mask.sum()
    return source


def fit(source):
    from downstreams.nu2flow import distributions
    from downstreams.nu2flow.unfolding import unfold
    obs = distributions.preprocess(source)
    for suffix in ('truth','reco_truthnu','reco_prednu'):
        col = 'dphi_ll_' + suffix
        obs[col] = obs[col].abs()
        assert obs[col].between(0,1,inclusive='right').all()
    assert np.isfinite(obs.to_numpy()).all()
    return unfold.main(df=obs)


def compare(base, frame, arm, step):
    row, bins = dict(arm=arm,step=step), []
    for key in OBS:
        col, ref = key+'_prednu_unfold_error', key+'_truthnu_unfold_error'
        np.testing.assert_allclose(base[ref], frame[ref], rtol=1e-12)
        b, m = base[col].to_numpy(), frame[col].to_numpy()
        assert len(b)==16 and np.isfinite([b,m]).all() and (np.array([b,m])>0).all()
        gain = 100*(1-m/b)
        row[key] = float(np.median(gain))
        bins.extend(dict(arm=arm,step=step,observable=key,mass_bin=i//4,observable_bin=i%4,
                         epoch115_sigma=b[i],dgpo_sigma=m[i]) for i in range(16))
    row['score_pct'] = float(np.mean([row[k] for k in SCORE]))
    return row, bins


def distances(source, mc, pred, evaluation):
    result = dict(fpd=fpd(cartesian(mc[evaluation]),cartesian(pred[evaluation,0])))
    for key,(pk,rk,var,_) in DIST.items():
        ref,val = [np.asarray(getattr(source[k],var)).flatten() for k in (rk,pk)]
        result['w1_'+key] = circular_w1(ref,val) if key=='nu_phi' else float(wasserstein_distance(ref,val))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--caches', type=Path, default=Path.home()/'ttbar-caches/reward-ablation')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    sys.path[:0] = [str(ANALYSIS/'scripts'), str(EVE), str(EVE/'scripts')]
    import ROOT
    ROOT.gROOT.SetBatch(True)
    from evenet.utilities.validation_cache import analysis_extra_fields
    hashes = pd.read_csv(HERE/'data/ttbar/fpd_history/fpd-every100.csv').set_index(['arm','policy_step'],verify_integrity=True)
    shared = read_validation(STATIC, {'ids','truth','partition','physics_keep'} | set(analysis_extra_fields()))
    select, keep = split(shared)
    out = a.output
    cache, sources = {}, []
    for arm, last in LAST.items():
        for step in range(0,last+1,STRIDE):
            nu, info = read_draw(a.caches, arm, step, shared, hashes)
            cache[arm,step] = nu
            sources.append(info)
        np.testing.assert_array_equal(cache[arm,0],cache['nominal',0])
    out.mkdir(parents=True, exist_ok=False)
    pre = cache['nominal',0]
    base = fit(particles(shared,pre,select & keep))
    rows, bins = [], []
    mc = cartesian(shared['truth'][select])
    for arm,last in LAST.items():
        for step in range(STRIDE,last+1,STRIDE):
            frame = fit(particles(shared,cache[arm,step],select & keep))
            row, values = compare(base,frame,arm,step)
            row['fpd'] = fpd(mc, cartesian(cache[arm,step][select,0]))
            rows.append(row)
            bins.extend(values)
            print('Selection',row,flush=True)
    scan, winners = rank_candidates(pd.DataFrame(rows))
    scan.to_csv(out/'selection.csv',index=False)
    pd.DataFrame(bins).to_csv(out/'selection-bins.csv',index=False)
    rule = dict(winners=winners, score=SCORE, last=LAST, stride=STRIDE, runs=RUNS, **RULE,
                split_sha256=SPLIT_SHA, selection_sha256=sha((out/'selection.csv').read_bytes()),
                selection=16903,evaluation=39440,selection_after_cuts=11596,evaluation_after_cuts=26789,
                predictions=sources)
    (out/'locked-selection.json').write_text(json.dumps(rule,indent=2)+'\n')
    print('Locked', winners, flush=True)
    evaluation = ~select
    ref = particles(shared,pre,evaluation & keep)
    base = fit(ref)
    metrics = [dict(arm='epoch115',step=0,**distances(ref,shared['truth'],pre,evaluation))]
    bins = []
    for arm,step in winners.items():
        nu = cache[arm,step]
        source = particles(shared,nu,evaluation & keep)
        row, values = compare(base,fit(source),arm,step)
        metrics.append(dict(arm=arm,step=step,**distances(source,shared['truth'],nu,evaluation)))
        bins.extend(values)
        print('Evaluation',row,flush=True)
    pd.DataFrame(metrics).to_csv(out/'evaluation-distances.csv',index=False)
    pd.DataFrame(bins).to_csv(out/'evaluation-bins.csv',index=False)


if __name__ == '__main__':
    main()
