"""Freeze per-event ttbar distribution inputs. Lines 13-107 are verbatim from
ml_pipeline/artifacts/paper_figures_ttbar_20261123/make_ttbar_figures.py (loading, ID/truth/cut checks,
native process_data); only the final save differs. Run with --bundle matched-mg5-k1.npz --best-step 7300."""
import argparse, contextlib, hashlib, importlib.util, io, json, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('--ml-pipeline', type=Path, required=True)
p.add_argument('--evenet', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--best-step', type=int, default=5300)
p.add_argument('--step-dir', type=Path, default=None, help='folder with step<N>-unfolding.csv, pretrain-unfolding.csv, per-bin.csv (steps without a saved cache)')
p.add_argument('--bundle', type=Path, default=None, help='matched prediction npz (ids, mc, epoch115, step<N>) for steps without a saved cache')
p.add_argument('--skip-distributions', action='store_true')
p.add_argument('--bins', type=int, default=70, help='common bin count for all four distribution panels (native: pT 30, eta 20, phi 16, mass 50)')
args = p.parse_args()
ML, EV, OUT = args.ml_pipeline.resolve(), args.evenet.resolve(), args.output.resolve()
MAC_ML = '/Users/yirenwu/Ztautau/ml_pipeline'
remap = lambda s: Path(str(s).replace(MAC_ML, str(ML)))
sys.path[:0] = [str(ML / 'scripts'), str(EV)]
ALIGN = ML / 'artifacts/ttbar_p4_refit500_aligned'
HIST = ALIGN / 'unfolding-latest-run-21/history'
BEST_RUN = ALIGN / 'unfolding-latest-run-13'          # contains step5300 + pretrain SVD tables
BEST = f'step{args.best_step}'
MM = 1 / 25.4
DOUBLE = 180 * MM
COL = {'pretrain': '#6E6E6E', BEST: '#D55E00'}
LAB = {'pretrain': 'Pretrained', BEST: 'DGPO'}
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
RC = {'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
      'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7.5, 'axes.linewidth': .6,
      'lines.linewidth': 1.1, 'savefig.dpi': 600, 'mathtext.fontset': 'dejavusans'}
provenance = {'inputs': {}, 'run_id': 'paper-ttbar-nu8-top-outer-p4-oracle30-refit500-plateau25-1gpu-batch2048-rollout32768-fit32768-k6-epoch115-run-01'}
def record(path): provenance['inputs'][str(path).replace(str(ML), MAC_ML)] = sha(path)

# ---------------------------------------------------------------- distributions
def load_downloaded_validation(root, item):
    """Verbatim contract of unfolding-latest-run-13/evaluate.py (sizes + parts + ids)."""
    for name, meta in item['files'].items(): assert (root / name).stat().st_size == meta['bytes']
    complete = json.loads((root / 'CACHE_COMPLETE.json').read_text())
    parts = sorted(q for q in complete['parts'] if q.startswith('cache/validation/'))
    assert parts == sorted(item['validation_parts']) and len(parts) == len(set(parts))
    chunks = []; n = 0
    for part in parts:
        meta = json.loads((root / part / 'part.json').read_text()); assert meta['role'] == 'validation'
        arrays = {k: np.load(root / part / f, allow_pickle=False) for k, f in meta['fields'].items() if part + '/' + f in item['files']}
        assert arrays['candidates'].shape == (meta['events'], 1, 2, 3) and np.isfinite(arrays['candidates']).all()
        chunks.append(arrays); n += meta['input_events']
    a = {k: np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
    assert len(a['ids']) == len(set(a['ids'].tolist())) == n
    order = sorted(range(n), key=lambda i: (a['ids'][i].rsplit(':', 1)[0], int(a['ids'][i].rsplit(':', 1)[1])))
    return {k: v[order] for k, v in a.items()}

if not args.skip_distributions:
    from evaluate_ttbar_pidm_refit_cache import load_validation
    from evaluate_ttbar_dgpo_pidm_cache import batch_for_analysis
    from evaluate_ttbar_four_arm_cache import plot_distributions
    from evenet.utilities.validation_cache import analysis_extra_fields
    from downstreams.nu2flow import distributions as d
    inv = json.loads((BEST_RUN / 'download_manifest.json').read_text())
    arms = {'pretrain': load_downloaded_validation(remap(inv['pretrain']['local_root']), inv['pretrain'])}
    if BEST in inv:
        arms[BEST] = load_downloaded_validation(remap(inv[BEST]['local_root']), inv[BEST])
    else:
        z = np.load(args.bundle); record(args.bundle)
        b = arms['pretrain']
        assert np.array_equal(z['ids'], b['ids']) and np.array_equal(z['mc'], b['truth'])
        assert np.array_equal(z['epoch115'], b['candidates'][:, 0]), 'bundle epoch115 draw != cache pretrain draw'
        arms[BEST] = {**b, 'candidates': z[BEST][:, None]}
    for k in arms:
        if k not in inv: continue
        root = remap(inv[k]['local_root'])
        ident = json.loads((root / 'pool_identity.json').read_text())
        man = json.loads((root / 'cache_manifest.json').read_text())['experiment']
        assert ident['candidates'] == 1 and ident['ddim_steps'] == 20 and man['seed'] == 42
        assert json.loads((root / 'validation_source.json').read_text())['step'] == inv[k]['step']
        record(root / 'CACHE_COMPLETE.json')
    aux_spec = json.loads((ML / 'artifacts/ttbar_pair_anchor/winner40-step4760-unfolding-run-01/download_manifest.json').read_text())['inputs']
    aux = load_validation(remap(aux_spec['local_root']), aux_spec)
    base = arms['pretrain']
    for k, a in arms.items():
        for f in ('ids', 'truth', 'physics_keep', 'oracle_valid', 'partition'):
            np.testing.assert_array_equal(a[f], aux[f], err_msg=k + f)
        for f in sorted(analysis_extra_fields() - set(a)): a[f] = aux[f]
    keep = base['physics_keep'].astype(bool)
    assert len(keep) == 56343 and keep.sum() == 38385
    sources = {k: d.process_data([batch_for_analysis({f: v[keep] for f, v in a.items()})], 'index == index') for k, a in arms.items()}
    spec = importlib.util.spec_from_file_location('native_tt2l', EV / 'RL/Unfolding/tt2l_two_model_unfolding.py')
    native = importlib.util.module_from_spec(spec); spec.loader.exec_module(native)
    assert native.TOP_KINEMATICS_PLOT['mass']['range'] == (100.0, 240.0)
    # display-only override of bin counts, ranges unchanged; EveNet file untouched
    native.TOP_KINEMATICS_PLOT = {**native.TOP_KINEMATICS_PLOT, 'mass': {**native.TOP_KINEMATICS_PLOT['mass'], 'bins': args.bins}}
    native.BINNING_CONFIG = {**native.BINNING_CONFIG, **{k: {**native.BINNING_CONFIG[k], 'num_bins': args.bins} for k in ('pt', 'eta', 'phi')}}
out = {}
for k, s in sources.items():
    out[f'{k}_nu_pt'] = np.asarray(s['predict'].pt, float); out[f'{k}_nu_eta'] = np.asarray(s['predict'].eta, float)
    out[f'{k}_nu_phi'] = np.asarray(s['predict'].phi, float); out[f'{k}_top_mass'] = np.asarray(s['top'].mass, float)
b = sources['pretrain']
out['mc_nu_pt'] = np.asarray(b['target'].pt, float); out['mc_nu_eta'] = np.asarray(b['target'].eta, float)
out['mc_nu_phi'] = np.asarray(b['target'].phi, float); out['mc_top_mass'] = np.asarray(b['plot_truth_top'].mass, float)
for k in list(out): print(k, out[k].shape)
for k in sources:
    assert np.array_equal(np.asarray(sources[k]['target'].pt), np.asarray(b['target'].pt)), k
out = {('pretrained' + k[8:] if k.startswith('pretrain_') else 'dgpo' + k[len(BEST):] if k.startswith(BEST) else k): v.astype(np.float64) for k, v in out.items()}
OUT.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT / 'ttbar-distribution-events.npz', **out)
provenance['selected_events'] = int(keep.sum()); provenance['input_events'] = int(len(keep)); provenance['best_step'] = args.best_step
provenance['arms'] = {'pretrained': 'matched epoch115 step-0 validation draw (raw K1/DDIM20, seed 42, batch 4096)', 'dgpo': f'DGPO 30/70 hybrid step {args.best_step}, same draw family', 'mc': 'MC neutrino; top mass = same reco b + lepton + MC neutrino'}
provenance['layout'] = 'each array: two legs of each selected event, flattened in native process_data order'
(OUT / 'provenance.json').write_text(json.dumps(provenance, indent=1) + '\n')
print('saved', OUT)
