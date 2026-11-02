#!/usr/bin/env python3
"""Compare transferable self-prompt checkpoint keys to resulting paired init.

This validates actual surviving source parameters, not their usefulness to unseen
human-video imitation. No model instantiation or optimizer restoration.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch


def metadata(path:Path,trusted:bool):
    ck=torch.load(path,map_location='cpu',weights_only=not trusted)
    sd=ck.get('agent_state_dict',{})
    return ck,sd

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--paired-init',type=Path,required=True)
    p.add_argument('--trusted-checkpoint',action='store_true')
    p.add_argument('--out',type=Path,default=Path('runs/audits/transfer_comparison.json'))
    a=p.parse_args()
    source,s=metadata(a.source,a.trusted_checkpoint);dest,d=metadata(a.paired_init,a.trusted_checkpoint)
    prefixes=('target.','obs_encoder.','state_encoder.','obs_proj.','E.','compiler.','wm.','effect_head.','prog_head.')
    groups={}
    for prefix in prefixes:
        keys=sorted(k for k in s if k.startswith(prefix))
        kept=[k for k in keys if k in d and s[k].shape==d[k].shape and torch.equal(s[k].cpu(),d[k].cpu())]
        changed=[k for k in keys if k in d and s[k].shape==d[k].shape and not torch.equal(s[k].cpu(),d[k].cpu())]
        groups[prefix]={'source_keys':len(keys),'identical':len(kept),'changed':len(changed),'absent_or_shape_mismatch':len(keys)-len(kept)-len(changed)}
    res={'source_stage':source.get('stage'),'paired_stage':dest.get('stage'),
         'source_bank_keys':sum(k.startswith('bank.') for k in s),
         'paired_bank_keys':sum(k.startswith('bank.') for k in d),
         'paired_task_registry':dest.get('task_registry'),
         'paired_bank_ready':dest.get('bank_ready'),
         'groups':groups,
         'warning':'Matching tensor keys do not guarantee correct normalization, data schema, or pretrained semantic transfer.'}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(res,indent=2,ensure_ascii=False))
    print(json.dumps(res,indent=2,ensure_ascii=False))
    print('Saved',a.out)
if __name__=='__main__':main()
