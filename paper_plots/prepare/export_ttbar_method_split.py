"""Select saved PIDM checkpoints with the DGPO 30% MG5 split.

Run with MyEve, ROOT, and the same cached references as the DGPO split.
The --check-local mode uses only selection events and never chooses a winner.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from export_ttbar_reward_split import (ANALYSIS, EVE, HERE, RUNS, SCORE, SPLIT_SHA, STATIC,
    compare, distances, fit, particles, read_validation, sha, split)
from ttbar_joint_rank import RULE, rank_candidates
from compute_fpd import cartesian, fpd
from fetch_ttbar_split import RUNS as PIDM_RUNS, SCRATCH

ABL = HERE/'data/ttbar/ablation'
DGPO = ABL/'reward-split-30-70'
ARMS = ['b1','velocity','c2']
BASE = dict(scratch='dgpo0', b1='pidm0', velocity='pidm0', c2='pidm0')
CLOCK = dict(scratch='epoch', b1='epoch', velocity='step', c2='step')
IDENTITIES = json.loads((ABL/'reference-identities.json').read_text())
EXPECTED = IDENTITIES['arms']
OLD = IDENTITIES['scratch']


def draw(shared, folder, arm, clock):
    meta = json.loads((folder/'pool_identity.json').read_text())
    chunk = 4096 if arm in ('scratch','dgpo0') else 2048
    if (meta['batch_size'] if 'batch_size' in meta else chunk) != chunk:
        raise ValueError('Wrong reference batch')
    if (meta['candidates'],meta['ddim_steps'],meta.get('seed',42)) != (1,20,42):
        raise ValueError('Expected K1/DDIM20 seed42')
    if arm=='scratch':
        if (meta['checkpoint']['epoch'] != clock or meta['weights']!='scratch state_dict'
                or meta['training_config_sha256'] != OLD['identity']['training_config_sha256']
                or meta['sha256'] != OLD['identity']['sha256']
                or Path(meta['checkpoint']['path']).parent.parent.name != SCRATCH):
            raise ValueError('Scratch provenance mismatch')
    elif arm!='dgpo0':
        if meta['weights'] != 'live state_dict; no EMA swap' or meta['world_size'] != 1:
            raise ValueError('Unexpected native PIDM sampler')
        actual = meta['epoch']+1 if arm=='b1' else meta['policy_updates']
        if actual != clock:
            raise ValueError('Checkpoint clock mismatch')
    fields = {'ids','truth'} if arm=='dgpo0' else {'ids','truth','physics_keep'}
    data = read_validation(folder, fields | {'candidates'})
    for key in fields:
        np.testing.assert_array_equal(data[key],shared[key])
    pred = data['candidates']
    if pred.shape != (56343,1,2,3) or not np.isfinite(pred).all():
        raise ValueError('Invalid raw K1 array')
    digest = sha(pred.tobytes())
    if arm in ('dgpo0','pidm0') or (arm=='b1' and clock==37) or (arm=='c2' and clock==60):
        known = EXPECTED['native/'+arm]
        if digest != known['candidates_sha256'] or meta['policy_sha256'] != known['policy_sha256']:
            raise ValueError('Prediction differs from archived paper source')
    if arm=='scratch' and clock==271 and digest != OLD['candidates_sha256']['scratch']:
        raise ValueError('Scratch draw differs from archived paper source')
    return pred, dict(arm=arm, clock=CLOCK.get(arm,'reference'), value=clock,
                      policy_sha256=meta['policy_sha256'], candidates_sha256=digest,
                      updates=meta.get('policy_updates',meta.get('checkpoint',{}).get('global_step')))


def inventory(root, arm):
    items = json.loads((root/f'{arm}.json').read_text())
    grid = [d['clock'] for d in items]
    if len(set(grid)) < 2 or grid != sorted(set(grid)):
        raise ValueError(f'Incomplete or ambiguous {arm} grid')
    if arm=='scratch':
        if any(not d['path'].startswith(SCRATCH+'/validation/') for d in items):
            raise ValueError('Wrong scratch directory')
    else:
        stride = 1 if arm=='b1' else 10
        minimum = dict(b1=37,velocity=60,c2=70)[arm]
        if grid[-1] < minimum or grid != list(range(stride,grid[-1]+1,stride)):
            raise ValueError(f'Missing scheduled {arm} validations: {grid}')
        for d in items:
            tag = 'epoch-%03d' % d['clock'] if arm=='b1' else 'step-%06d' % d['clock']
            if d['path'] != f'paper/ttbar/{PIDM_RUNS[arm]}/validation/{tag}':
                raise ValueError('Foreign PIDM validation')
    return {d['clock']:root/d['path'] for d in items}


def write(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--caches',type=Path,default=Path.home()/'ttbar-caches')
    p.add_argument('--inputs',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--check-local',action='store_true')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    a = p.parse_args()
    sys.path[:0] = [str(ANALYSIS/'scripts'),str(EVE),str(EVE/'scripts')]
    import ROOT
    ROOT.gROOT.SetBatch(True)
    from evenet.utilities.validation_cache import analysis_extra_fields
    shared = read_validation(STATIC, {'ids','partition','truth','physics_keep'} | set(analysis_extra_fields()))
    sel, keep = split(shared)
    assert json.loads((DGPO/'locked-selection.json').read_text())['split_sha256']==SPLIT_SHA
    dev, test = sel & keep, ~sel & keep
    if a.check_local:
        grids = dict(scratch={271:EVE/'artifacts/ttbar-scratch-validation-run-01'},b1={37:a.caches/'b1'})
    else:
        if not a.inputs:
            p.error('Specify --inputs from fetch_ttbar_split.py')
        grids = {arm:inventory(a.inputs, arm) for arm in a.arms}
    refs = dict(dgpo0=a.caches/'reward-ablation'/RUNS['nominal']/'validation/step-000000',pidm0=a.caches/'pidm0')
    ref = {key:draw(shared,refs[key],key,0) for key in sorted({BASE[k] for k in grids})}
    dev_ref = {k:fit(particles(shared,v[0],dev)) for k,v in ref.items()}
    if 'dgpo0' in dev_ref:
        frozen = pd.read_csv(DGPO/'selection-bins.csv').query("arm=='nominal' and step==500")
        for key,g in frozen.groupby('observable'):
            np.testing.assert_allclose(dev_ref['dgpo0'][key+'_prednu_unfold_error'],g.epoch115_sigma,rtol=1e-12)
    out = a.output
    out.mkdir(parents=True,exist_ok=False)
    sources = [v[1] for v in ref.values()]
    rows, bins = [], []
    mc = cartesian(shared['truth'][sel])
    for arm,items in grids.items():
        for clock,folder in items.items():
            pred,info = draw(shared,folder,arm,clock)
            sources.append(info)
            row,values = compare(dev_ref[BASE[arm]],fit(particles(shared,pred,dev)),arm,clock)
            row['fpd'] = fpd(mc, cartesian(pred[sel,0]))
            rows.append(row)
            bins.extend(values)
            print('Selection only',row,flush=True)
    scan = pd.DataFrame(rows)
    if not a.check_local:
        scan, winners = rank_candidates(scan)
    scan.to_csv(out/'selection.csv',index=False)
    pd.DataFrame(bins).to_csv(out/'selection-bins.csv',index=False)
    if a.check_local:
        write(out/'check-only.json',dict(split_sha256=SPLIT_SHA, no_evaluation=True, sources=sources))
        return
    write(out/'locked-selection.json',dict(split_sha256=SPLIT_SHA, score=SCORE, winners=winners, **RULE,
          clock=CLOCK,baseline=BASE,selection_sha256=sha((out/'selection.csv').read_bytes()),sources=sources))
    base, metrics, bins = {}, [], []
    for key,(pred,_) in ref.items():
        s = particles(shared,pred,test)
        base[key] = fit(s)
        metrics.append(dict(arm=key,step=0,**distances(s,shared['truth'],pred,~sel)))
    for arm,clock in winners.items():
        pred,info = draw(shared,grids[arm][clock],arm,clock)
        if info not in sources:
            raise ValueError('Changed prediction after lock')
        s = particles(shared,pred,test)
        row,values = compare(base[BASE[arm]],fit(s),arm,clock)
        metrics.append(dict(arm=arm,step=clock,**distances(s,shared['truth'],pred,~sel)))
        bins.extend(values)
        print('Evaluation',row,flush=True)
    pd.DataFrame(metrics).to_csv(out/'evaluation-distances.csv',index=False)
    pd.DataFrame(bins).to_csv(out/'evaluation-bins.csv',index=False)


if __name__ == '__main__':
    main()
