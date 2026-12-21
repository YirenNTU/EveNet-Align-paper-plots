"""Read only completed validation shards from NERSC. No allocation or inference."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess

ROOT = '/pscratch/sd/y/yiren/Preference_Optimization'
RUNS = {
    'b1': 'ttbar-cartesian-p4-b1-p4-0p01-single-gpu-run-01',
    'velocity': 'ttbar-velocity-classifier-only-bce0p01-refit1-run-01',
    'c2': 'ttbar-cartesian-c2-bce0p01-nu8-top-outer-refit1-run-01',
}
SCRATCH = 'ttbar-visible-film-full-mg5-scratch-run-01'
SWEEP = 'split-sweep-k1-ddim20-run-01'


def inspect_remote(root, runs, scratch, sweep, include):
    import json
    from pathlib import Path
    base = Path(root)
    output = {}
    for arm in include:
        paths = []
        if arm == 'scratch_loss':
            root = base/scratch/'validation'
            out = root/'scratch-val30-loss-run-01'
            if not (out/'SWEEP_COMPLETE.json').is_file():
                output[arm] = []
                continue
            lock = json.loads((out/'locked-selection.json').read_text())
            if lock != json.loads((out/'SWEEP_COMPLETE.json').read_text()):
                raise ValueError('Scratch loss selection changed')
            epoch = lock['winner']
            path = Path(lock['cache'])
            if path not in (out/f'epoch-{epoch:04d}', root/'best-k1-ddim20-run-01'):
                raise ValueError('Unexpected selected cache')
            ck, = [c for c in lock['checkpoints'] if c['epoch']==epoch]
            if json.loads((path/'pool_identity.json').read_text())['checkpoint'] != ck:
                raise ValueError('Scratch winner changed')
            paths.append((epoch,path))
        elif arm == 'scratch':
            root = base/scratch/'validation'
            if not (root/sweep/'SWEEP_COMPLETE.json').is_file():
                output[arm] = []
                continue
            items = json.loads((root/sweep/'SWEEP_COMPLETE.json').read_text())
            if items != json.loads((root/sweep/'candidates.json').read_text()):
                raise ValueError('Changed scratch inventory')
            for item in items:
                path = Path(item['cache'])
                if path.parent not in (root,root/sweep):
                    raise ValueError('Unexpected scratch path')
                if json.loads((path/'pool_identity.json').read_text())['checkpoint'] != item['checkpoint']:
                    raise ValueError('Scratch candidate changed')
                paths.append((item['checkpoint']['epoch'],path))
        else:
            root = base/'paper/ttbar'/runs[arm]/'validation'
            prefix = 'epoch-' if arm=='b1' else 'step-'
            for p in sorted(root.glob(prefix+'*')):
                suffix = p.name[len(prefix):]
                if suffix.isdigit() and int(suffix)>0 and (arm=='b1' or int(suffix)%10==0):
                    paths.append((int(suffix),p))
        output[arm] = []
        for clock,path in paths:
            meta = json.loads((path/'CACHE_COMPLETE.json').read_text())
            files = ['CACHE_COMPLETE.json','pool_identity.json']
            for name in meta['parts']:
                if not name.startswith('cache/validation/') or '..' in Path(name).parts:
                    raise ValueError('Validation inputs only')
                part = json.loads((path/name/'part.json').read_text())
                files.append(name+'/part.json')
                for field in ['ids','truth','physics_keep','candidates']:
                    file = part['fields'][field]
                    if Path(file).name != file or not file.endswith('.npy'):
                        raise ValueError('Unexpected array filename')
                    files.append(name+'/'+file)
            output[arm].append(dict(clock=clock,path=str(path.relative_to(base)),files=files))
    return output


def main():
    import inspect
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',required=True,type=Path)
    p.add_argument('--arms',nargs='+',choices=[*RUNS,'scratch','scratch_loss'],default=[*RUNS,'scratch_loss'])
    a = p.parse_args()
    host = 'yiren@perlmutter.nersc.gov'
    ssh = ['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=12','-i',str(Path.home()/'.ssh/nersc')]
    args = (ROOT,RUNS,SCRATCH,SWEEP,a.arms)
    script = inspect.getsource(inspect_remote)+'\nimport json\nprint(json.dumps(inspect_remote(*'+repr(args)+')))\n'
    inv = json.loads(subprocess.check_output([*ssh,host,'python3 -'],input=script,text=True))
    a.dest.mkdir(parents=True,exist_ok=True)
    for arm, items in inv.items():
        if not items:
            print('No complete sweep yet:',arm)
            continue
        print(arm,[d['clock'] for d in items],flush=True)
        files = [d['path']+'/'+file for d in items for file in d['files']]
        if arm == 'scratch_loss':
            files.append(SCRATCH+'/validation/scratch-val30-loss-run-01/locked-selection.json')
        if any(Path(f).is_absolute() or '..' in Path(f).parts or '\n' in f for f in files):
            raise ValueError('Invalid validation path')
        subprocess.run(['rsync','-act','--files-from=-','-e',shlex.join(ssh),host+':'+ROOT+'/',str(a.dest)+'/'],
                       input='\n'.join(files)+'\n',text=True,check=True)
        meta = [{k:d[k] for k in ('clock','path')} for d in items]
        (a.dest/(arm+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
    if any(not items for items in inv.values()):
        raise SystemExit('Missing requested predictions. Run the scratch sweep first if required.')


if __name__ == '__main__':
    main()
