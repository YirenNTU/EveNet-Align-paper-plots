"""Lock the Ztautau checkpoint using full validation only. Reuse the ttbar rank convention."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import sqrtm

from ttbar_joint_rank import rank_candidates

N = 595012
C = [f'C_{a}{b}' for a in 'nrk' for b in 'nrk']
STEPS = list(range(0, 17001, 500))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fpd(truth, model):
    """Same empirical Fréchet statistic as compute_fpd.fpd, from mean and sample covariance."""
    mu = np.array(truth['mean'])
    cov = np.array(truth['cov'])
    sd = np.sqrt(np.diag(cov))
    scale = np.outer(sd, sd)
    d = (mu - model['mean']) / sd
    a = cov / scale
    b = np.array(model['cov']) / scale
    root = sqrtm(a @ b)
    if np.max(np.abs(root.imag)) > 1e-10:
        raise ValueError('Complex covariance root')
    value = d @ d + np.trace(a + b - 2 * root.real)
    if not np.isfinite(value) or value < -1e-11:
        raise ValueError('Invalid FPD')
    return max(float(value), 0.0)


def select(source, history, out):
    raw = [json.loads(line) for line in source.read_text().splitlines()]
    hist = pd.read_csv(history, float_precision='round_trip').set_index('global_step')
    if [r['step'] for r in raw] != STEPS or sorted(hist.index) != STEPS:
        raise ValueError('Incomplete or duplicate step grid')
    base = raw[0]
    rows = []
    for row in raw:
        step = row['step']
        if (row['events'] != N or row['ids_sha256'] != base['ids_sha256'] or row['truth'] != base['truth']
                or (step and not row['checkpoint'].endswith(f'step={step}.ckpt'))):
            raise ValueError(f'Inconsistent checkpoint or validation sample at {step}')
        for k, v in row['sigma'].items():
            np.testing.assert_allclose(v, hist.loc[step, 'sigma_'+k], rtol=1e-12, atol=0)
        gains = {k: 100 * (1-row['sigma'][k]/base['sigma'][k]) for k in C}
        rows.append(dict(arm='ztautau', step=step, fpd=fpd(row['truth'], row['model']),
                         score_pct=float(np.median(list(gains.values()))), **gains))
    table, winners = rank_candidates(pd.DataFrame(rows[1:]))
    winner = winners['ztautau']
    table['rank_sum'] = table.rank_fpd + table.rank_unfold
    table['selected'] = table.step == winner
    table = table.rename(columns={'rank_unfold':'rank_uncertainty', 'score_pct':'median_Cij_reduction_pct',
                                  **{k:k+'_reduction_pct' for k in C}})
    table = table.sort_values(['rank_sum', 'step'])
    chosen = next(r for r in raw if r['step']==winner)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out/'selection.csv', index=False)
    lock = dict(process='Ztautau', events=N, population='STIC-filtered full validation',
                step=winner, checkpoint=chosen['checkpoint'], checkpoint_exists=chosen['exists'],
                step_zero='epoch287 reference only', reference_fpd=rows[0]['fpd'],
                steps=STEPS[1:], features=['delta_theta_a','delta_phi_a','delta_theta_b','delta_phi_b'],
                fpd='Empirical Gaussian Frechet distance squared, standardized by MC target mean and sample SD (ddof 1). Raw saved angular offsets in radians.',
                uncertainty='Median of 100*(1-sigma_DGPO/sigma_pretrain) across nine ordered Cij. Mean absolute up/down errors from the signal-only Asimov fits.',
                rule='Minimum rank sum. Ascending FPD, descending median reduction, average component ties, earliest step on a sum tie.',
                matched_initial_noise=False, holdout_metrics_used=False,
                ids_sha256=base['ids_sha256'], validation_history_sha256=sha(history),
                moments_sha256=sha(source), selection_sha256=sha(out/'selection.csv'),
                manifest_sha256=chosen['manifest_sha256'],fit_sha256=chosen['fit_sha256'])
    (out/'locked-selection.json').write_text(json.dumps(lock, indent=2, allow_nan=False)+'\n')
    print(table[['step','fpd','median_Cij_reduction_pct','rank_fpd','rank_uncertainty','rank_sum','selected']].head(10).to_string(index=False))
    print(chosen['checkpoint'], chosen['exists'])


if __name__=='__main__':
    data = Path(__file__).resolve().parents[1]/'data/ztautau'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=data/'selection/moments.jsonl')
    parser.add_argument('--history', type=Path, default=data/'history/training-history-all.csv')
    parser.add_argument('--out', type=Path, default=data/'selection')
    args = parser.parse_args()
    select(args.source, args.history, args.out)
