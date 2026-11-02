#!/usr/bin/env python3
"""Inspect paired-task update budgets under fixed epochs and effective batch size.

Default --counts mode is CPU-only and requires no project dependencies.
Optional --probe-dataset mode constructs each original paired dataset in metadata-only
mode using the installed project; this can still be slow and use significant RAM.
Never decodes video for task-count probe, but the LeRobot metadata loaders run.
"""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/'drop_in'))
from examples.baselines.hypericl.training.budget import calculate_budget


def parse_counts(values):
    out={}
    for v in values:
        k,n=v.split('=',1);out[str(k)]=int(n)
    return out


def probe_data(repo:Path, human_template:str, sim_template:str, batch_size:int,accum:int):
    sys.path.insert(0,str(repo.resolve()))
    from examples.baselines.hypericl.config import HyperICLArgs
    from examples.baselines.hypericl.train_hypericl_imitator import build_dataloader
    out={}
    for n in (15,30,45):
        args=HyperICLArgs()
        args.stage='A'; args.skip_human_video_ab=True
        args.human_dataset_file=human_template.format(n=n)
        args.sim_dataset_file=sim_template.format(n=n)
        args.num_workers=0
        args.persistent_workers=False
        args.batch_size=batch_size
        args.grad_accum_steps=accum
        dl=build_dataloader(args)
        data=dl.dataset
        stats={}
        if hasattr(data,'task_to_sim_indices'):
            paired={sim for _human,sim in data.paired_tasks}
            stats={'per_sim_task':{str(k):len(v) for k,v in data.task_to_sim_indices.items() if k in paired}}
        out[str(n)]={'samples':len(data),'paired_tasks':len(data.paired_tasks),**stats}
        del data,dl
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--counts',nargs='*',default=[],help='e.g. 15=12000 30=24000 45=36000')
    p.add_argument('--probe-dataset',action='store_true')
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--human-template',default='examples/baselines/lerobot_dataset/config/exp_configs/human_train_config_{n}.json')
    p.add_argument('--sim-template',default='examples/baselines/lerobot_dataset/config/exp_configs/sim_train_config_{n}.json')
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--grad-accum',type=int,default=1)
    p.add_argument('--out',type=Path,default=Path('runs/audits/update_budget'))
    a=p.parse_args()
    if not a.counts and not a.probe_dataset:p.error('Provide --counts OR --probe-dataset')
    counts=parse_counts(a.counts)
    probe=probe_data(a.repo,a.human_template,a.sim_template,a.batch_size,a.grad_accum) if a.probe_dataset else {}
    counts.update({k:v['samples'] for k,v in probe.items()})
    rows=[]
    for k,n in sorted(counts.items(),key=lambda x:int(x[0])):
        b=calculate_budget(n,a.epochs,a.batch_size,a.grad_accum)
        rows.append({'train_tasks':int(k),**b.to_dict(),
                     'task_count_actual':probe.get(k,{}).get('paired_tasks'),
                     'samples_per_paired_task_avg':n/probe[k]['paired_tasks'] if k in probe and probe[k]['paired_tasks'] else None})
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'budget.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    m=min(r['total_updates'] for r in rows)
    report={'budgets':rows,'minimum_total_updates_for_equal_step_control':m,
            'note':['same epochs != same optimizer updates for varying dataset sizes',
                    'same epochs approximately equal per-sample exposure only with equal augmentation / sampling',
                    'CosineAnnealingLR T_max differs because it is derived from total optimizer steps.',
                    'equal step experiment needs an explicit update cap AND identical LR step schedule; do not just stop at epoch boundary.',
                    'per-task exposure may still differ if per-task sample sizes differ or task sampling is imbalanced'],
            'dataset_probe':probe}
    (a.out/'budget.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps({'total_updates':{r['train_tasks']:r['total_updates'] for r in rows},
                      'equal_step_target':m},indent=2))
    print('Saved',a.out)
if __name__=='__main__':main()
