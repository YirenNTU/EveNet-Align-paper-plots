"""Read only saved full-validation K1 columns. Stream sufficient statistics per step."""
import json, hashlib, sys
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
root=Path('/pscratch/sd/y/yiren/Preference_Optimization/paper/ztautau/refit500-p4-full-validation-history-run-01')
base=Path('/pscratch/sd/y/yiren/paper_release/full-validation-paper-run-01/tau')
read=lambda p: json.loads(p.read_text())
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
ids=['source_sample_index','source_file_index','source_event_index','source_event_key']
target=[f'x_invisible:{a}:{b}' for a in [0,1] for b in [0,1]]
pred=[f'evenet_invisible_{a}_{b}' for a in 'ab' for b in ['theta','phi']]
valid=['x_invisible_mask:0','x_invisible_mask:1','evenet_invisible_a_valid','evenet_invisible_b_valid']
def moments(x):
    assert x.shape==(595012,4) and np.isfinite(x).all()
    return dict(mean=x.mean(0).tolist(),cov=np.cov(x,rowvar=False,ddof=1).tolist(),sha256=hashlib.sha256(x.astype('<f4').tobytes()).hexdigest())
ref=None
selection=read(base/'filtered/filter_manifest.json')
assert selection['complete'] and selection['rows_out']==595012
run=read(root/'step17000/settings.json')['run_directory']
for step in [0]+list(range(500,17001,500)):
    arm='step'+str(step) if step else 'epoch287'
    out=root/arm if step else base
    folder=out/'prediction'/arm
    mp=folder/'prediction_manifest.json'
    m=read(mp)
    assert m['diffusion_state']=='state_dict' and m['num_steps']==20 and m.get('classification_source','input_truth_labels')=='input_truth_labels'
    ckpt=Path(m['diffusion_checkpoint'])
    if step:
        cfg=read(out/'settings.json'); ready=read(out/'readiness.json')
        assert (out/'GENERATION_COMPLETE').is_file() and cfg['events']==595012
        assert cfg['step']==step and str(ckpt)==cfg['checkpoint']==ready['checkpoint'] and cfg['run_directory']==run
        assert all(ready[k] for k in ('unique_ids','normalization_equal','same_pretrained_weights','ordered_feature_schema_equal','raw_K1'))
        assert ckpt.name.endswith('step='+str(step)+'.ckpt')
    else:
        assert ckpt==base/'snapshots/pretrain.ckpt'
    files=sorted(folder.glob('*__evenet_pred.parquet'))
    assert len(files)==129
    keyhash=hashlib.sha256()
    preds=[]; truth=[]
    for f in files:
        table=pq.ParquetFile(f).read(columns=ids+target+pred+valid+['event_weight','classification','evenet_class_index'],use_threads=False)
        assert np.array_equal(table["classification"].to_numpy(),table["evenet_class_index"].to_numpy())
        assert all(col.null_count==0 for col in table.columns)
        assert all(table[k].to_numpy().all() for k in valid)
        assert (table['event_weight'].to_numpy()==0.002560913795605302).all()
        keyhash.update(np.column_stack([table[k].to_numpy() for k in ids]).astype('<i8').tobytes())
        preds.append(np.column_stack([table[k].to_numpy() for k in pred]))
        truth.append(np.column_stack([table[k].to_numpy() for k in target]))
    tm=moments(np.concatenate(truth).astype(float))
    pm=moments(np.concatenate(preds).astype(float))
    ident=keyhash.hexdigest()
    if not step: ref=ident,tm
    assert (ident,tm)==ref
    fit=out/'forward'/arm/'fit-10bins/ForwardFoldingProcessor_asimovdata/combined/fit_parameters.json'
    fits=read(fit)
    assert len(fits)==15 and all(v['success'] for v in fits.values())
    sigmas={k:sum(abs(v['poi_uncertainties']['delta_'+k][a]) for a in ['up','down'])/2 for k,v in fits.items()}
    print(json.dumps(dict(step=step,arm=arm,checkpoint=str(ckpt),exists=ckpt.is_file(),manifest_sha256=sha(mp),fit_sha256=sha(fit),ids_sha256=ident,truth=tm,model=pm,sigma=sigmas,events=595012),allow_nan=False),flush=True)
