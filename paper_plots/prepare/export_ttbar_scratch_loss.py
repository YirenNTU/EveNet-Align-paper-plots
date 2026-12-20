"""Evaluate the minimum 30% val/loss scratch checkpoint on the 70% MG5 subset."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from export_ttbar_method_split import DGPO, OLD, draw, write, SCRATCH
from export_ttbar_reward_split import (
    ANALYSIS, EVE, RUNS, SCORE, SPLIT_SHA, STATIC, compare, distances, fit,
    particles, read_validation, split,
)


def validate_selection(lock):
    reference = OLD['identity']
    if (lock['criterion']!='min_val_loss_30pct' or lock['split_sha256']!=SPLIT_SHA
            or (lock['events'],lock['seed'],lock['batch_size'])!=(16903,42,1024)
            or lock['training_config_sha256']!=reference['training_config_sha256']
            or lock['data_sha256']!=reference['sha256']):
        raise ValueError('Wrong selection protocol')
    epochs = [222,247,271,286,296]
    scores = lock['scores']
    if [s['epoch'] for s in scores]!=epochs or [c['epoch'] for c in lock['checkpoints']]!=epochs:
        raise ValueError('Incomplete scratch selection')
    for row, ck in zip(scores,lock['checkpoints']):
        if row['sha256']!=ck['sha256'] or not np.isfinite(row['val_loss_30']) or row['val_loss_30']<0:
            raise ValueError('Invalid selection loss or checkpoint')
    winner = min(scores,key=lambda r:(r['val_loss_30'],r['epoch']))['epoch']
    if winner!=lock['winner']:
        raise ValueError('Winner differs from minimum 30% validation loss')
    return winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--caches', type=Path, default=Path.home()/'ttbar-caches')
    args = parser.parse_args()
    lock = json.loads((args.inputs/SCRATCH/'validation/scratch-val30-loss-run-01/locked-selection.json').read_text())
    epoch = validate_selection(lock)
    item, = json.loads((args.inputs/'scratch_loss.json').read_text())
    if item['clock'] != epoch or not item['path'].startswith(SCRATCH+'/validation/') or '..' in Path(item['path']).parts:
        raise ValueError('Unexpected scratch cache path')
    scratch = args.inputs/item['path']
    meta = json.loads((scratch/'pool_identity.json').read_text())
    ckpt, = [ck for ck in lock['checkpoints'] if ck['epoch']==epoch]
    if meta['checkpoint'] != ckpt or not meta['validation_only']:
        raise ValueError('Wrong selected prediction')
    sys.path[:0] = [str(ANALYSIS/'scripts'), str(EVE), str(EVE/'scripts')]
    import ROOT
    ROOT.gROOT.SetBatch(True)
    from evenet.utilities.validation_cache import analysis_extra_fields
    shared = read_validation(STATIC, {'ids','partition','truth','physics_keep'} | set(analysis_extra_fields()))
    selection, keep = split(shared)
    evaluation = ~selection
    mask = evaluation & keep
    ref = args.caches/'reward-ablation'/RUNS['nominal']/'validation/step-000000'
    base, ref_info = draw(shared, ref, 'dgpo0', 0)
    pred, info = draw(shared, scratch, 'scratch', epoch)
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    write(out/'locked-selection.json', dict(lock, score=SCORE, sources=[ref_info,info],
          evaluation=int(evaluation.sum()), evaluation_after_cuts=int(mask.sum())))
    pd.DataFrame(lock['scores']).to_csv(out/'selection-loss.csv', index=False)
    baseline = particles(shared, base, mask)
    target = particles(shared, pred, mask)
    row, bins = compare(fit(baseline), fit(target), 'scratch', epoch)
    metrics = pd.DataFrame([
        dict(arm=arm, step=step, **distances(source, shared['truth'], arr, evaluation))
        for arm, step, source, arr in [('dgpo0',0,baseline,base), ('scratch',epoch,target,pred)]])
    old = pd.read_csv(DGPO/'evaluation-distances.csv').set_index('arm').loc['epoch115']
    np.testing.assert_allclose(metrics.set_index('arm').loc['dgpo0'], old, rtol=1e-9, atol=1e-12)
    frame = pd.DataFrame(bins)
    keys = ['observable','mass_bin','observable_bin']
    frozen = pd.read_csv(DGPO/'evaluation-bins.csv').query("arm=='nominal'")
    np.testing.assert_allclose(frame.sort_values(keys).epoch115_sigma,
                               frozen.sort_values(keys).epoch115_sigma, rtol=1e-12, atol=0)
    frame.to_csv(out/'evaluation-bins.csv', index=False)
    metrics.to_csv(out/'evaluation-distances.csv', index=False)
    print('Evaluation', row)


if __name__ == '__main__':
    main()
