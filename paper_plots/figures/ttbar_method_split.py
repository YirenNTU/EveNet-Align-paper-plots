"""Frozen TT2L methods on the same retrospective 30% selection and 70% evaluation IDs."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prepare.ttbar_joint_rank import checked_scan
from figures.common import figsize, repo_path, savefig, sha256, write_outputs
from figures.ttbar_ablation import DIST_OBS, render_scorecard
from figures.ttbar_reward_ablation import load, medians, OBS, SCORE
from styles.style import BASE_COLORS

LABELS = {'b1':'PIDM p4', 'c2':'PIDM hybrid','velocity':'PIDM classifier','scratch':'Scratch'}
GRIDS = {'b1':range(1,38),'velocity':range(10,61,10),'c2':range(10,71,10)}


def additional(folder, arms, split_digest):
    lock = json.loads((folder/'locked-selection.json').read_text())
    assert lock['score'] == SCORE and lock['split_sha256'] == split_digest
    assert sha256(folder/'selection.csv') == lock['selection_sha256']
    assert set(lock['winners']) == set(arms)
    saved = pd.read_csv(folder/'selection.csv').set_index(['arm','step'],verify_integrity=True)
    dev = medians(pd.read_csv(folder/'selection-bins.csv'))
    final = medians(pd.read_csv(folder/'evaluation-bins.csv'))
    assert len(final)==len(arms) and len(saved)==len(dev)
    dev = checked_scan(saved, dev, lock)
    dist = pd.read_csv(folder/'evaluation-distances.csv').set_index('arm',verify_integrity=True)
    baseline_arm = 'dgpo0' if arms == ['scratch'] else 'pidm0'
    assert set(dist.index) == set(arms) | {baseline_arm} and dist.loc[baseline_arm, 'step'] == 0
    assert [r['value'] for r in lock['sources'] if r['arm'] == baseline_arm] == [0]
    rows = []
    for arm in arms:
        scans = dev.loc[arm]
        records = [r for r in lock['sources'] if r['arm']==arm]
        assert sorted(r['value'] for r in records)==list(scans.index)
        assert len(scans)>=2
        if arm in GRIDS:
            assert list(scans.index)==list(GRIDS[arm])
        chosen = int(scans.mean_rank.idxmin())
        assert chosen==dist.loc[arm,'step']==lock['winners'][arm]
        values = final.loc[(arm,chosen)]
        baseline = lock['baseline'][arm]
        assert baseline == ('dgpo0' if arm=='scratch' else 'pidm0')
        epoch = arm in ('b1', 'scratch')
        assert lock['clock'][arm] == ('epoch' if epoch else 'step')
        label = ('epoch ' if epoch else '')+str(chosen)
        row = dict(arm=arm, method=f'{LABELS[arm]} ({label})',family='Scratch' if arm=='scratch' else 'PIDM',
                   policy_step=None if epoch else chosen, epoch=chosen if epoch else None,
                   selection_score_pct=scans.loc[chosen,"score_pct"], selection_mean_rank=scans.loc[chosen,"mean_rank"],
                   selection_fpd=scans.loc[chosen,"fpd"], evaluation_score_pct=values.score_pct)
        for col in ['fpd']+['w1_'+k for k in DIST_OBS]:
            x,y = dist.loc[arm,col], dist.loc[baseline,col]
            assert np.isfinite([x,y]).all() and y>0 and x>=0
            row[col+'_reduction_pct'] = 100*(1-x/y)
        row.update({f'unfold_{k}_median_reduction_pct':values[k] for k in OBS})
        rows.append(row)
    return pd.DataFrame(rows), dev


def scratch_loss(folder, split_digest):
    lock = json.loads((folder/'locked-selection.json').read_text())
    assert lock['criterion']=='min_val_loss_30pct' and lock['split_sha256']==split_digest
    assert lock['score']==SCORE and (lock['events'],lock['evaluation'],lock['evaluation_after_cuts'])==(16903,39440,26789)
    loss = pd.read_csv(folder/'selection-loss.csv',float_precision='round_trip')
    assert loss.to_dict('records')==lock['scores']
    assert loss.epoch.tolist()==[222,247,271,286,296]
    assert [(r['epoch'],r['sha256']) for r in lock['checkpoints']]==list(zip(loss.epoch,loss.sha256))
    assert np.isfinite(loss.val_loss_30).all() and (loss.val_loss_30>=0).all()
    epoch = int(loss.loc[loss.val_loss_30.idxmin(),'epoch'])
    assert epoch==lock['winner']
    assert [(s['arm'],s['value']) for s in lock['sources']]==[('dgpo0',0),('scratch',epoch)]
    dist = pd.read_csv(folder/'evaluation-distances.csv').set_index('arm',verify_integrity=True)
    assert dist.step.to_dict()==dict(dgpo0=0,scratch=epoch)
    final = medians(pd.read_csv(folder/'evaluation-bins.csv'))
    assert list(final.index)==[('scratch',epoch)]
    values = final.loc[('scratch',epoch)]
    row = dict(arm='scratch',method=f'Scratch (epoch {epoch})',family='Scratch',epoch=epoch,
               selection_val_loss=loss.val_loss_30.min(), evaluation_score_pct=values.score_pct)
    for col in ['fpd']+['w1_'+k for k in DIST_OBS]:
        x,y = dist.loc['scratch',col],dist.loc['dgpo0',col]
        assert np.isfinite([x,y]).all() and y>0 and x>=0
        row[col+'_reduction_pct'] = 100*(1-x/y)
    row.update({f'unfold_{k}_median_reduction_pct':values[k] for k in OBS})
    return pd.DataFrame([row])


def make(cfg, style, out_root, formats):
    reward, _, frozen = load(repo_path(cfg['reward']), [('nominal','DGPO hybrid'),('truth','DGPO oracle'),('classifier','DGPO classifier')])
    pidm, dev = additional(repo_path(cfg['pidm']),['b1','velocity','c2'],frozen['split_sha256'])
    tables = [reward,pidm]
    inputs = [cfg['reward'],cfg['pidm']]
    scratch = scratch_loss(repo_path(cfg['scratch']),frozen['split_sha256'])
    tables.insert(0,scratch)
    inputs.append(cfg['scratch'])
    summary = pd.concat(tables,ignore_index=True).astype(dict(epoch='Int64',policy_step='Int64'))
    dest = out_root/cfg['out']
    written = render_scorecard(cfg,style,out_root,formats,summary,'w1',OBS)
    with style.context():
        fig, axes = plt.subplots(1,2,figsize=figsize(180,62),layout='constrained',sharey=True)
        for arm,i,color,marker in [('b1',0,'orange','s'),('velocity',1,'pink','^'),('c2',1,'vermilion','o')]:
            scan = dev.loc[arm].score_pct
            axes[i].plot(scan.index,scan,color=BASE_COLORS[color],label=LABELS[arm],marker=marker,ms=3)
            chosen = int(dev.loc[arm].mean_rank.idxmin())
            axes[i].scatter(chosen,scan.loc[chosen],marker='*',s=100,c=BASE_COLORS[color],
                            edgecolors='black',linewidths=.5,zorder=5)
        for ax, label in zip(axes,['Completed epochs','Policy updates']):
            ax.set_xlabel(label)
            ax.axhline(0,color='0.4',lw=.65,ls='--')
            ax.legend(loc='lower left' if ax is axes[0] else 'upper left',fontsize=7)
            ax.margins(y=.22)
        axes[0].set_ylabel('Uncertainty reduction (%)')
        written += savefig(fig,dest,'ttbar-pidm-selection-30pct',formats)
        plt.close(fig)
    caption = """Each DGPO and PIDM method minimizes the mean of two within-run ranks.
Lower FPD on 16,903 MG5 events and higher uncertainty reduction on 11,596 passing cuts receive equal weight.
The earliest checkpoint breaks ties. PIDM hybrid steps 20, 30, 60 and 70 tie, so step 20 is selected.
Stars mark the PIDM choices. Each curve averages the median reductions for leading-top pT, pair pT, pair
rapidity and absolute dilepton Δφ/π. Step zero serves as the matched reference and is excluded from ranking.
The scorecard reports relative reductions on the remaining 39,440 events for FPD and 26,789 after TT2L cuts
for W₁ and SVD. Each unfolded entry is a median over 16 joint bins with pair mass. Positive means better.
The two 115-epoch reference draws use chunks of 2,048 for PIDM and 4,096 for other methods.
Each split uses its own response and spectrum with K1/DDIM20 and RooUnfoldSvd kreg 7, Hunfold(2).
The calculation excludes response MC uncertainty. This is a retrospective split of previously monitored data.
The ranking selected among saved predictions. PIDM p4 used full-validation loss for early stopping."""
    caption += ('\nScratch minimizes supervised diffusion validation loss on the same 16,903 events before cuts. '
                    'The original full-validation loss influenced which five checkpoints were retained. '
                    'Only the winner contributes to this row. The shared epoch-115 model was selected using full-validation diffusion loss.')
    write_outputs(dest,tables={'source-table.csv':summary,'pidm-selection.csv':dev.reset_index()},
                  caption=caption,provenance=dict(split_sha256=frozen['split_sha256'],
                  sources={d+'/'+f.name:sha256(f) for d in inputs for f in sorted(repo_path(d).iterdir()) if f.suffix in ('.csv','.json')}))
    return written
