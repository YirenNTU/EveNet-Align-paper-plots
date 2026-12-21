"""Publish the 70% evaluation tables using the three locked selection manifests."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compute_fpd import cartesian, fpd
from export_ttbar_method_split import draw as other_draw, inventory
from export_ttbar_panels import draw, setup, BINS, TT
from export_ttbar_reward_split import OBS, DIST, SPLIT_SHA, distances, particles, sha

LABELS = dict(dgpo0='Epoch 115 (DGPO draw)', pidm0='Epoch 115 (PIDM draw)', scratch='Scratch',
              nominal='DGPO hybrid', truth='DGPO oracle', classifier='DGPO classifier',
              b1='PIDM p4', velocity='PIDM classifier', c2='PIDM hybrid')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    shared,sel,keep=setup()
    evaluation=~sel
    mask=evaluation & keep
    folders = [TT/'ablation'/f for f in ['reward-split-30-70','pidm-split-30-70','scratch-val30-loss']]
    locks=[json.loads((f/'locked-selection.json').read_text()) for f in folders]
    assert all(lock['split_sha256']==SPLIT_SHA for lock in locks)
    epochs={'scratch':locks[2]['winner'], 'b1':locks[1]['winners']['b1']}
    winners=dict(dgpo0=0,pidm0=0,scratch=epochs['scratch'],**locks[0]['winners'],**locks[1]['winners'])
    known = pd.concat([pd.read_csv(f/'evaluation-distances.csv') for f in folders]).replace({'arm':{'epoch115':'dgpo0'}})
    bins = pd.concat([pd.read_csv(f/'evaluation-bins.csv') for f in folders])
    rows,frames,hist,w1,fd,metadata={},{},[],[],[],{}
    for arm,name in LABELS.items():
        step=winners[arm]
        base='pidm0' if arm in ('pidm0','b1','velocity','c2') else 'dgpo0'
        if arm=='dgpo0' or arm in locks[0]['winners']:
            pred,meta=draw(shared,'nominal' if arm=='dgpo0' else arm,step)
        else:
            if arm=='pidm0':
                folder=Path.home()/'ttbar-caches/pidm0'
            elif arm=='scratch':
                item,=json.loads((args.inputs/'scratch_loss.json').read_text())
                assert item['clock']==step
                folder=args.inputs/item['path']
            else:
                folder=inventory(args.inputs,arm)[step]
            pred,meta=other_draw(shared,folder,arm,step)
            assert meta in locks[2 if arm=='scratch' else 1]['sources']
        metadata[arm]=meta
        src=particles(shared,pred,mask)
        metrics=distances(src,shared['truth'],pred,evaluation)
        for k,v in metrics.items():
            old=known.loc[(known.arm==arm)&(known.step==step),k]
            assert len(old)>0
            np.testing.assert_allclose(old,v,rtol=1e-9,atol=1e-12)
        step_id=None if arm in epochs else step
        common=dict(protocol='native',arm=arm,baseline=base,policy_step=step_id,epoch=epochs.get(arm))
        row=rows[arm]=dict(common,method=name,chunk_events=4096 if base=='dgpo0' else 2048,
                            fd_events=int(evaluation.sum()),w1_svd_events=int(mask.sum()),fd_full=metrics['fpd'],
                            fd_tt2l=fpd(cartesian(shared['truth'][mask]),cartesian(pred[mask,0])))
        for col in ('fd_full','fd_tt2l'):
            row[col+'_reduction_pct']=100*(1-row[col]/rows[base][col])
        fd.append(dict(common,method=name,events=row['fd_events'],fpd_full=row['fd_full'],baseline_arm=base,
                       baseline_fpd_full=rows[base]['fd_full'],reduction_pct=row['fd_full_reduction_pct']))
        refarm={'dgpo0':'nominal','pidm0':'b1'}.get(arm,arm)
        t=bins[bins.arm==refarm].copy()
        assert len(t)==80 and set(t.step)=={winners[refarm]}
        if base==arm:
            t['dgpo_sigma']=t.epoch115_sigma
        t=t.drop(columns=['step']).rename(columns={'epoch115_sigma':'sigma_epoch115','dgpo_sigma':'sigma_model'})
        t=t.assign(**common,reduction_pct=100*(1-t.sigma_model/t.sigma_epoch115))
        frames[arm]=t
        for obs in OBS:
            gain=t[t.observable==obs].reduction_pct
            assert len(gain)==16
            row[f'svd_{obs}_median_reduction_pct']=gain.median()
            row[f'svd_{obs}_bins_improved']=int((gain>0).sum())
        scaled=[]
        for obs,(pk,rk,attr,unit) in DIST.items():
            x,y=[np.asarray(getattr(src[k],attr),float).ravel() for k in (pk,rk)]
            scale=np.pi if obs=='nu_phi' else y.std(ddof=1)
            col='w1_'+obs
            row[col]=metrics[col]
            row[col+'_reduction_pct']=100*(1-row[col]/rows[base][col])
            scaled.append(row[col]/scale)
            w1.append(dict(common,observable=obs,unit=unit,reference_scale=scale,
                reference='reco visibles + MC neutrino' if obs=='top_mass' else 'MC neutrino',
                W1=row[col],W1_epoch115=rows[base][col],relative_reduction_pct=row[col+'_reduction_pct']))
            lo,hi,n=BINS[obs]
            edges=np.linspace(lo,hi,n+1)
            bounds=np.r_[-np.inf,edges,np.inf]
            mc,model=[np.r_[(a<lo).sum(),np.histogram(a,edges)[0],(a>hi).sum()] for a in (y,x)]
            assert mc.sum()==model.sum()==2*mask.sum()
            for j in range(n+2):
                hist.append(dict(protocol='native',arm=arm,observable=obs,bin=j,low=bounds[j],
                                 high=bounds[j+1],mc_count=mc[j],model_count=model[j]))
        row['w1_scaled_mean']=np.mean(scaled)
        row['w1_scaled_mean_reduction_pct']=100*(1-row['w1_scaled_mean']/rows[base]['w1_scaled_mean'])
        print(arm,step,flush=True)
    args.output.mkdir(parents=True,exist_ok=False)
    for name,table in [('methods-comparison',pd.DataFrame(rows.values())),('unfolded-by-bin',pd.concat(frames.values())),
                       ('w1-marginals',pd.DataFrame(w1)),('fpd-full-validation',pd.DataFrame(fd)),
                       ('distribution-histograms',pd.DataFrame(hist))]:
        for col in ('epoch','policy_step'):
            if col in table:
                table[col]=table[col].astype('Int64')
        table.to_csv(args.output/(name+'.csv'),index=False)
    prov=dict(subset='evaluation',split_sha256=SPLIT_SHA,events=39440,selected_events=26789,arms=metadata,
              locks={f.name:sha((f/'locked-selection.json').read_bytes()) for f in folders},
              fpd='Empirical six-component FPD on all 39,440 evaluation events, MC standard deviation with ddof=1',
              w1='MC sample standard deviation for linear observables, pi for circular phi',
              clocks='Epoch for scratch and b1. All other methods use policy updates.')
    (args.output/'method-comparison-provenance.json').write_text(json.dumps(prov,indent=2)+'\n')


if __name__=='__main__':
    main()
