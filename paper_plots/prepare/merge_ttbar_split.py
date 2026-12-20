"""Join completed per-arm TT2L split results, checking locked scores and shared references."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from ttbar_joint_rank import RULE, rank_candidates


def merge(inputs, output):
    lock, seen, winners, sources = {}, set(), {}, {}
    tables = {name: [] for name in ['selection.csv', 'selection-bins.csv', 'evaluation-bins.csv', 'evaluation-distances.csv']}
    origin = {}
    for folder in inputs:
        source = folder / 'locked-selection.json'
        info = json.loads(source.read_text())
        if hashlib.sha256((folder/'selection.csv').read_bytes()).hexdigest() != info['selection_sha256']:
            raise ValueError('Selection changed after lock')
        if any(info.get(k) != v for k,v in RULE.items()):
            raise ValueError('Unexpected selection rule')
        for key in ('split_sha256','clock','baseline','score',*RULE):
            if lock.setdefault(key,info[key]) != info[key]:
                raise ValueError(f'Incompatible {key}')
        arms = set(info['winners'])
        if seen.intersection(arms):
            raise ValueError('Repeated method')
        seen.update(arms)
        winners.update(info['winners'])
        for arm in arms:
            origin[arm] = hashlib.sha256(source.read_bytes()).hexdigest()
        for item in info['sources']:
            if sources.setdefault((item['arm'],item['value']),item) != item:
                raise ValueError('Different cache identities')
        for name,frames in tables.items():
            df = pd.read_csv(folder/name,float_precision='round_trip')
            expected = set(arms)
            if name=='evaluation-distances.csv':
                expected.update(info['baseline'][arm] for arm in arms)
            if set(df.arm) != expected:
                raise ValueError(f'Wrong methods in {name}')
            if name.startswith('evaluation'):
                for arm in arms:
                    if set(df[df.arm==arm].step) != {winners[arm]}:
                        raise ValueError('Non-selected candidate in evaluation')
            frames.append(df)
    frames = {k:pd.concat(t,ignore_index=True) for k,t in tables.items()}
    checked, chosen = rank_candidates(frames['selection.csv'])
    if chosen != winners or not checked.equals(frames['selection.csv']):
        raise ValueError('Invalid per-arm checkpoint ranks')
    refs = frames['evaluation-distances.csv'].drop_duplicates()
    if refs.arm.duplicated().any():
        raise ValueError('Mismatched epoch-115 distances')
    frames['evaluation-distances.csv'] = refs
    output.mkdir(exist_ok=False,parents=True)
    for file,frame in frames.items():
        frame.to_csv(output/file,index=False)
    lock.update(winners=winners, sources=list(sources.values()), original_lock_sha256=origin,
                selection_sha256=hashlib.sha256((output/'selection.csv').read_bytes()).hexdigest())
    (output/'locked-selection.json').write_text(json.dumps(lock,indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',nargs='+',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    merge(args.inputs,args.output)
