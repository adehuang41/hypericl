#!/usr/bin/env python3
"""Hierarchical descriptive diagnostics for HyperICL uploaded evaluation CSVs.

This is observational. Do not treat per-episode results within 5 tasks as independent
cross-task generalization evidence. No statistical significance test is assumed.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import pandas as pd


def _bool_flag(s):
    return str(s).lower() in ('true','1','yes')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--task-summary',type=Path,required=True)
    ap.add_argument('--env-summary',type=Path,required=True)
    ap.add_argument('--overall-summary',type=Path)
    ap.add_argument('--family',default='baseline')
    ap.add_argument('--stage',default='D')
    ap.add_argument('--refine',default='false')
    ap.add_argument('--split',default='unseen')
    ap.add_argument('--metric',default='success_once_mean')
    ap.add_argument('--out',type=Path,default=Path('runs/audits/eval_hierarchy'))
    a=ap.parse_args()
    task=pd.read_csv(a.task_summary);env=pd.read_csv(a.env_summary)
    need={'train_tasks','task',a.metric,'experiment_family','stage','refine','split'}
    if not need.issubset(task.columns):raise ValueError(f'Missing columns: {need-set(task.columns)}')
    if 'level' not in env:raise ValueError('env_summary missing level')
    mask=lambda d:(d.experiment_family==a.family)&(d.stage.astype(str)==a.stage)&(d.refine.astype(str).str.lower()==str(a.refine).lower())&(d.split==a.split)
    task=task.loc[mask(task)].copy();env=env.loc[mask(env)].copy()
    if task.empty or env.empty:raise ValueError('Filter produced no rows')
    # Detect duplicate evaluations for same task/scale; do not silently average repeated records.
    dup=task.duplicated(['train_tasks','task'],keep=False)
    if dup.any():raise ValueError('Duplicate scale/task records; add variant or seed filters before comparing: '+str(task[dup][['train_tasks','task']].to_dict('records')[:5]))
    scales=sorted(task.train_tasks.unique());task_matrix=task.pivot(index='task',columns='train_tasks',values=a.metric).reindex(columns=scales)
    if task_matrix.isna().any().any():raise ValueError('Missing task×scale cells; cannot decompose aggregate')
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    task_matrix.to_csv(out/'task_matrix.csv')
    base=scales[0];large=scales[-1]
    contrib=(task_matrix[large]-task_matrix[base])/len(task_matrix)*100
    decomp=pd.DataFrame({'task':contrib.index,'from_sr_pct':task_matrix[base].values*100,
                         'to_sr_pct':task_matrix[large].values*100,'contribution_to_mean_change_pp':contrib.values})
    decomp=decomp.sort_values('contribution_to_mean_change_pp')
    decomp.to_csv(out/'task_decomposition.csv',index=False)
    e=env.groupby(['train_tasks','level']).apply(lambda g:(g[a.metric]*g.num_episodes).sum()/g.num_episodes.sum(),include_groups=False).unstack('train_tasks')
    e.to_csv(out/'level_matrix.csv')
    mean=task_matrix.mean(axis=0)*100
    data={'family':a.family,'stage':a.stage,'split':a.split,'refine':a.refine,'metric':a.metric,
          'scale_mean_pct':{str(k):float(v) for k,v in mean.items()},
          'total_change_pp':float(mean[large]-mean[base]),
          'decomposition_sum_pp':float(decomp.contribution_to_mean_change_pp.sum()),
          'largest_loss_task':str(decomp.iloc[0].task),
          'cautions':['Only one result per task×scale; no training-seed confidence interval.',
                      'Level means are weighted by reported num_episodes.',
                      'A task mean is a benchmark-task average; independent tasks, not rollout count, are the relevant generalization unit.',
                      'If evaluations use different env seeds, these are unpaired differences.']}
    (out/'summary.json').write_text(json.dumps(data,indent=2,ensure_ascii=False))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4.6))
    for t,row in task_matrix.iterrows():ax.plot(scales,row.values*100,marker='o',label=t)
    ax.set_xticks(scales);ax.set_ylim(bottom=0);ax.set_ylabel('Success once (%)');ax.set_xlabel('Train tasks')
    ax.set_title(f'{a.family}/{a.stage} {a.split}: per-task scaling')
    ax.legend(loc='upper right',fontsize=7,ncol=2);ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(out/'per_task_scaling.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5))
    img=ax.imshow(task_matrix.values*100,aspect='auto',vmin=0,vmax=100,cmap='viridis')
    ax.set_xticks(range(len(scales)),scales);ax.set_yticks(range(len(task_matrix)),list(task_matrix.index))
    ax.set_xlabel('Train tasks');ax.set_title('Unseen task success matrix');fig.colorbar(img,ax=ax,label='Success once (%)')
    fig.tight_layout();fig.savefig(out/'task_heatmap.png',dpi=165);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for col in e:ax.plot(e.index,e[col]*100,marker='o',label=f'{col} tasks')
    ax.set_xlabel('Level');ax.set_ylabel('Success once (%)');ax.set_title('Unseen success by imitation level')
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'by_level.png',dpi=165);plt.close(fig)
    print(json.dumps(data,ensure_ascii=False,indent=2));print('Saved',out)
if __name__=='__main__':main()
