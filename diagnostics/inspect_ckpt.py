#!/usr/bin/env python3
"""Inspect checkpoint architecture/optimizer/stage metadata. Only load trusted checkpoints."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('ckpt',type=Path)
    ap.add_argument('--allow-trusted-pickle',action='store_true',help='unsafe for untrusted files')
    ap.add_argument('--out',type=Path,default=None)
    args=ap.parse_args()
    try:
        ck=torch.load(args.ckpt, map_location='cpu', weights_only=not args.allow_trusted_pickle, mmap=True)
    except Exception as exc:
        raise SystemExit(f'Unable to safely read checkpoint: {exc}\nUse --allow-trusted-pickle ONLY for a checkpoint you trust.')
    sd=ck.get('agent_state_dict',{})
    args_dict=ck.get('args',{})
    if not isinstance(args_dict,dict):args_dict={'raw_type':str(type(args_dict))}
    report={'checkpoint':str(args.ckpt),'stage':ck.get('stage'),'step':ck.get('global_step'),
            'epoch':ck.get('epoch'),'bank_ready':ck.get('bank_ready'),'tasks':ck.get('task_registry',[]),
            'has_optimizer':ck.get('optimizer_state_dict') is not None,
            'has_scheduler':ck.get('scheduler_state_dict') is not None,
            'selected_config':{k:args_dict.get(k) for k in ('target','stage','dit_dim','dit_depth','n_atoms','rank','total_epochs','batch_size','grad_accum_steps','w_world','w_prog','ttt_steps_train')},
            'state_count':len(sd),
            'zero_residual_head_keys':[k for k,v in sd.items() if '.res_head.' in k and torch.is_tensor(v) and int(torch.count_nonzero(v))==0],
            'note':'Zero residual heads alone are suspicious; confirm via gradient probe and output statistics.'}
    output=json.dumps(report,ensure_ascii=False,indent=2,default=str)
    print(output)
    if args.out:args.out.write_text(output+'\n',encoding='utf-8')

if __name__=='__main__':main()
