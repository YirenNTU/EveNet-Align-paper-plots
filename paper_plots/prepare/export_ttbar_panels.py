"""Rebuild the TT2L paper panels from the locked split and local K1 predictions.

Use MyEve with the ml_pipeline and EveNet-private checkouts. Only the winning
hybrid and its reference enter the 70% plots. Training curves use selection IDs.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from export_ttbar_reward_split import (
    ANALYSIS, DIST, EVE, HERE, OBS, SPLIT_SHA, STATIC, distances, fit, particles,
    read_draw, read_validation, sha, split,
)

TT = HERE/'data/ttbar'
REWARD = TT/'ablation/reward-split-30-70'
LOCK = json.loads((REWARD/'locked-selection.json').read_text())
STEP = LOCK['winners']['nominal']
ROOT_CACHE = Path.home()/'ttbar-caches/reward-ablation'
HASHES = pd.DataFrame(LOCK['predictions']).replace({'arm':{'nominal':'hybrid'}}).set_index(['arm','step'])
BINS = dict(nu_pt=(0,150,30),nu_eta=(-4,4,20),nu_phi=(-np.pi,np.pi,16),top_mass=(100,240,50))


def setup():
    sys.path[:0] = [str(ANALYSIS/'scripts'),str(EVE),str(EVE/'scripts')]
    import ROOT
    ROOT.gROOT.SetBatch(True)
    ROOT.TH1.AddDirectory(False)
    from evenet.utilities.validation_cache import analysis_extra_fields
    shared = read_validation(STATIC, {'ids','truth','partition','physics_keep'} | set(analysis_extra_fields()))
    sel, keep = split(shared)
    assert LOCK['split_sha256']==SPLIT_SHA and LOCK["stride"] == 100
    assert sha((REWARD/'selection.csv').read_bytes())==LOCK['selection_sha256']
    return shared, sel, keep


def draw(shared,arm,step):
    pred,info = read_draw(ROOT_CACHE,arm,step,shared,HASHES)
    assert info in LOCK['predictions']
    return pred,info


def save(folder, prov, **tables):
    folder.mkdir(exist_ok=False,parents=True)
    for name,table in tables.items():
        table.to_csv(folder/(name+'.csv'),index=False)
    prov = dict(prov, split_sha256=SPLIT_SHA, selection_lock_sha256=sha((REWARD/'locked-selection.json').read_bytes()))
    (folder/'provenance.json').write_text(json.dumps(prov,indent=2,allow_nan=False)+'\n')


def evaluation(out, shared, sel, keep):
    from downstreams.nu2flow import distributions
    mask = ~sel & keep
    expected = pd.read_csv(REWARD/'evaluation-bins.csv').query("arm=='nominal'").sort_values(['mass_bin','observable_bin'])
    assert set(expected.step)=={STEP} and mask.sum()==26789
    metrics = pd.read_csv(REWARD/'evaluation-distances.csv').set_index('arm')
    frames, arrays, fits, sources, counts = {}, {}, {}, {}, []
    for name,step,key,arm in [('pretrain',0,'pretrained','dgpo0'),(f'step{STEP}',STEP,'dgpo','nominal')]:
        pred, sources[name] = draw(shared,'nominal',step)
        src = particles(shared,pred,mask)
        vals = distances(src,shared['truth'],pred,~sel)
        np.testing.assert_allclose(list(vals.values()),metrics.loc['nominal' if step else 'epoch115',list(vals)],rtol=1e-9)
        fits[name] = fit(src)
        frames[name] = distributions.preprocess(src)
        for suffix in ('truth','reco_truthnu','reco_prednu'):
            col = 'dphi_ll_'+suffix
            frames[name][col] = frames[name][col].abs()
        for var,(pk,rk,attr,_) in DIST.items():
            a,r = [np.asarray(getattr(src[k],attr),float) for k in (pk,rk)]
            assert a.shape==r.shape==(26789,2)
            arrays[key+'_'+var] = a
            np.testing.assert_array_equal(arrays.setdefault('mc_'+var,r),r)
            lo,hi,n = BINS[var]
            edges = np.linspace(lo,hi,n+1)
            mc,model = [np.histogram(x,edges)[0] for x in (r,a)]
            for j in range(n):
                counts.append(dict(protocol='native',arm=arm,observable=var,bin=j,low=edges[j],
                                   high=edges[j+1],mc_count=mc[j],model_count=model[j]))
    prov = dict(subset='evaluation',input_events=int((~sel).sum()),selected_events=int(mask.sum()),
                best_step=STEP,inputs=sources,seed=42,ddim_steps=20,candidates=1)
    save(out/'distributions',dict(prov,bins=BINS,style='scripts/evaluate_ttbar_four_arm_cache.py::plot_distributions',
         reference='MC neutrinos plus reconstructed visible objects for top mass'),
         **{'distribution-histograms':pd.DataFrame(counts)})
    np.savez_compressed(out/'distributions/ttbar-distribution-events.npz',**arrays)
    rows = []
    pre, dg = fits.values()
    for obs in OBS:
        ref = expected[expected.observable==obs]
        a,b = [f[obs+'_prednu_unfold_error'].to_numpy() for f in (pre,dg)]
        c = pre[obs+'_truthnu_unfold_error'].to_numpy()
        np.testing.assert_allclose(a,ref.epoch115_sigma,rtol=1e-11)
        np.testing.assert_allclose(b,ref.dgpo_sigma,rtol=1e-11)
        for j in range(16):
            rows.append(dict(observable=obs,bin=j,mtt_bin=j//4,observable_bin=j%4,
                parton_truth_count=pre[obs+'_truthnu_truth_content'].iloc[j],sigma_mc_neutrino=c[j],
                sigma_pretrained=a[j],sigma_dgpo=b[j],ratio_pretrained_to_mcnu=a[j]/c[j],
                ratio_dgpo_to_mcnu=b[j]/c[j],reduction_vs_pretrained_percent=100*(1-b[j]/a[j])))
    save(out/'unfolding_bins',prov,**{'source-table':pd.DataFrame(rows)})
    from stress_split_ttbar import stress
    stress(out,frames,pre,prov)


def selection_bins():
    table=pd.read_csv(REWARD/'selection-bins.csv')
    zeros=table[table.step==LOCK['stride']].copy()
    zeros['dgpo_sigma']=zeros.epoch115_sigma
    zeros['step']=0
    all_bins=pd.concat([zeros,table],ignore_index=True)
    all_bins['bin']=4*all_bins.mass_bin+all_bins.observable_bin
    all_bins['reduction_pct']=100*(1-all_bins.dgpo_sigma/all_bins.epoch115_sigma)
    return all_bins.rename(columns={'dgpo_sigma':'sigma','epoch115_sigma':'baseline_sigma','mass_bin':'mtt_bin'})


def history(out,shared,sel,keep):
    bins=selection_bins()
    hybrid=bins[bins.arm=='nominal'].rename(columns={'reduction_pct':'reduction_percent'})
    summary=hybrid.groupby(['observable','step'],as_index=False).reduction_percent.median()
    info=dict(subset='selection',events=int(sel.sum()),selected_events=int((sel & keep).sum()),
              svd='RooUnfoldSvd kreg 7 Hunfold(2), absolute dphi_ll/pi',winners=LOCK['winners'],stride=LOCK['stride'])
    save(out/'history',info,**{'ttbar-per-bin-history':hybrid,'ttbar-history':summary})
    curves, fpd_rows, runs, inputs = [],[],{},{}
    for arm,last in LOCK['last'].items():
        key = 'hybrid' if arm=='nominal' else arm
        winner=LOCK['winners'][arm]
        for step in range(0,last+1,LOCK['stride']):
            pred,record=draw(shared,arm,step)
            inputs[arm+str(step)] = record
            data = distances(particles(shared,pred,sel & keep),shared['truth'],pred,sel)
            if step==0:
                base=data
            ratio=data['fpd']/base['fpd']
            if step==winner:
                runs[key]=dict(run=LOCK['runs'][arm],selected_step=winner,selection_reduction_pct=100*(1-ratio))
            fpd_rows.append(dict(arm=key,policy_step=step,every_stride=True,reported_checkpoint=step==winner,
                                 events=int(sel.sum()),fpd=data['fpd'],fpd_ratio=ratio,reduction_pct=100*(1-ratio),
                                 candidates_sha256=record['candidates_sha256']))
            for obs,(_,_,_,unit) in DIST.items():
                x,y = data['w1_'+obs],base['w1_'+obs]
                curves.append(dict(arm=arm,step=step,observable=obs,unit=unit,pretrain_w1=y,model_w1=x,
                                   improvement_pct=100*(1-x/y)))
        print('History',arm,last,flush=True)
    save(out/'reward_history_every100',dict(info,inputs=inputs,w1='unbinned Wasserstein-1, circular phi'),
         **{'per-bin':bins,'distributions-w1':pd.DataFrame(curves)})
    save(out/'fpd_history',dict(info,runs=runs,definition='Squared Frechet distance of six MC-standardized Cartesian components'),
         **{'fpd-every100':pd.DataFrame(fpd_rows)})


def group(out,shared,sel,keep):
    from downstreams.nu2flow import distributions
    from downstreams.nu2flow.unfolding import unfold
    from stress_ttbar_unfolding_bias import labels_from_binned
    from bootstrap_ttbar_group import paired
    provenance=json.loads((TT/'group_size/provenance.json').read_text())
    mask=sel & keep
    group_steps=provenance['steps']
    summaries=selection_bins().query("arm=='nominal' and step in @group_steps").copy()
    summaries['arm']='k6'
    codes,frames,rows={},{},[]
    for arm in ('k3','k6'):
        for step in provenance['steps']:
            info=provenance['inputs'][arm+str(step)]
            folder=ROOT_CACHE/info['run']/'validation'/f'step-{step:06d}'
            meta=json.loads((folder/'pool_identity.json').read_text())
            assert meta['policy_sha256']==info['policy_sha256']
            assert (meta['candidates'],meta['ddim_steps'])==(1,20)
            if arm=='k6':
                assert info['candidates_sha256']==HASHES.loc[('hybrid',step),'candidates_sha256']
                if step!=6000:
                    continue
            read=read_validation(folder)
            for field in ['ids','truth']:
                np.testing.assert_array_equal(shared[field],read[field])
            pred=read['candidates']
            assert sha(pred.tobytes())==info['candidates_sha256']
            src=particles(shared,pred,mask)
            frame=fit(src)
            if step==6000:
                frames[arm]=frame
                df=distributions.preprocess(src)
                for suffix in ('truth','reco_truthnu','reco_prednu'):
                    col='dphi_ll_'+suffix
                    df[col]=df[col].abs()
                binned=unfold.pre_bin(df,unfold.hist_setup())
                for key in OBS:
                    r=labels_from_binned(binned,key+'_prednu_final')
                    t=labels_from_binned(binned,key+'_truth_final')
                    assert min(r.min(),t.min())>=0
                    codes[arm,key]=16*r+t
            for key in OBS:
                sigma=frame[key+'_prednu_unfold_error'].to_numpy()
                other=summaries[(summaries.step==step)&(summaries.observable==key)].sort_values('bin')
                if arm=='k6' or step==0:
                    np.testing.assert_allclose(sigma,other.sigma,rtol=1e-10)
                if arm=='k3':
                    part=other.copy()
                    part['arm']='k3'
                    part['sigma']=sigma
                    part['reduction_pct']=100*(1-part.sigma/part.baseline_sigma)
                    rows.append(part)
    stats=paired(codes,frames,EVE,OBS)
    provenance.pop('checks',None)
    provenance.update(selected_events=int(mask.sum()),subset='selection',events=int(sel.sum()),
                      bootstrap=dict(replicas=1000,seed=20261124,method='paired event percentile 95%, rebuild response and spectrum'))
    save(out/'group_size',provenance,**{'per-bin':pd.concat([summaries,*rows],ignore_index=True),
         'bootstrap-k3-vs-k6-step6000':stats})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=['evaluation','history','group'],required=True)
    args=parser.parse_args()
    globals()[args.phase](args.output,*setup())
