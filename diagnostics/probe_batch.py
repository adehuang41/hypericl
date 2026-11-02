#!/usr/bin/env python3
"""Inspect real paired dataset output without instantiating the model or DINO backbone.
Override default config paths using --overrides JSON object, e.g. {"human_root": "..."}.
"""
from __future__ import annotations
import argparse, dataclasses, json, sys
from pathlib import Path


def shape_or_type(x):
    if isinstance(x, dict): return {k:shape_or_type(v) for k,v in x.items()}
    if hasattr(x,'shape'): return {'shape':list(x.shape),'dtype':str(getattr(x,'dtype','?'))}
    if isinstance(x,(list,tuple)): return {'type':type(x).__name__, 'len':len(x), 'example_type':type(x[0]).__name__ if x else None}
    return {'type':type(x).__name__, 'value':repr(x)[:120]}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo', required=True, type=Path)
    ap.add_argument('--overrides', default='{}', help='JSON object of HyperICLArgs field overrides')
    ap.add_argument('--stage',choices=['A','B','C','D','E'],default='D')
    ap.add_argument('--out',type=Path, default=Path('batch_contract.json'))
    args=ap.parse_args();sys.path.insert(0,str(args.repo.resolve()))
    from examples.baselines.hypericl.config import HyperICLArgs
    from examples.baselines.hypericl.train_hypericl_imitator import build_dataloader
    params=json.loads(args.overrides)
    cfg=HyperICLArgs()
    for k,v in params.items():
        if not hasattr(cfg,k):raise ValueError(f'Unknown HyperICLArgs field: {k}')
        setattr(cfg,k,v)
    cfg.stage=args.stage
    cfg.num_workers=0; cfg.persistent_workers=False; cfg.batch_size=max(2,min(cfg.batch_size,4))
    dl=build_dataloader(cfg);batch=next(iter(dl))
    assert isinstance(batch,dict),f'Expected dict, got {type(batch)}'
    keys=set(batch)
    checks={'robot_next_obs': 'robot_next_obs' in keys,
            'robot_video': 'robot_video' in keys,
            'progress': 'robot_progress' in keys or {'robot_frame_index','robot_episode_length'}.issubset(keys),
            'prompt_video': ('human_video' in keys or 'prompt_video' in keys)}
    payload={'stage':args.stage,'batch_structure':shape_or_type(batch),'supervision_available':checks,
             'note':'Presence of fields only, not proof of nonzero gradients or correct alignment.'}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Supervision available:',checks);print('Written',args.out)

if __name__=='__main__':main()
