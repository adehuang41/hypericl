#!/usr/bin/env python3
"""Verify 15/30/45 manifest nesting, duplicates, train-eval overlaps and task identities.

Works without importing LeRobot or reading full datasets. Manifest uses JSON lists
of objects (e.g. [{"repo_id":"...","split":"train"}, ...]).
Be careful: nested repo IDs do not guarantee identical episode subsets or trajectories.
"""
from __future__ import annotations
import argparse,json
from collections import Counter
from pathlib import Path


def load_manifest(p:Path):
    obj=json.loads(p.read_text())
    if isinstance(obj,dict):
        if 'datasets' in obj:obj=obj['datasets']
        elif 'sources' in obj:obj=obj['sources']
    if not isinstance(obj,list):raise ValueError(f'{p}: expected list')
    if not all(isinstance(x,dict) for x in obj):raise ValueError(f'{p}: expected dict entries')
    repo=[str(x.get('repo_id',x.get('task_id',''))) for x in obj]
    if any(not x for x in repo):raise ValueError(f'{p}: missing repo/task id')
    return obj,repo


def audit(manifests:dict[str,Path], eval_manifest:Path|None=None):
    raw={}; seq={}
    for name,p in manifests.items():raw[name],seq[name]=load_manifest(p)
    named=sorted(seq,key=lambda x:int(x) if x.isdigit() else x)
    details={}
    for name in named:
        cs=Counter(seq[name]);details[name]={
           'file':str(manifests[name]),'entries':len(seq[name]),'unique_repo_ids':len(cs),
           'duplicates':{k:v for k,v in cs.items() if v>1},
           'split_counts':dict(Counter(str(e.get('split','train')) for e in raw[name])),
        }
    nesting=[]
    for a,b in zip(named,named[1:]):
        sa,sb=set(seq[a]),set(seq[b]);missing=sorted(sa-sb);added=sorted(sb-sa)
        rows_a={str(x.get('repo_id',x.get('task_id'))):x for x in raw[a]}
        rows_b={str(x.get('repo_id',x.get('task_id'))):x for x in raw[b]}
        changed=[key for key in sorted(sa&sb) if rows_a[key]!=rows_b[key]]
        nesting.append({'smaller':a,'larger':b,'strict_nested':not missing and bool(added),
                        'missing_from_larger':missing,'added':added,
                        'shared_repo_config_changed':changed,
                        'strict_manifest_row_nesting':not missing and bool(added) and not changed,
                        'warning':'same repo_id alone does not guarantee matching episode subsets or sample counts'})
    overlaps={}
    if eval_manifest:
        _,eval_ids=load_manifest(eval_manifest)
        for name in named:overlaps[name]=sorted(set(seq[name])&set(eval_ids))
    return {'manifests':details,'nesting':nesting,'train_eval_repo_overlap':overlaps,
            'warning':'Use task mapping + episode hashes to rule out semantic and episode-level leakage.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--human',nargs=3,metavar=('H15','H30','H45'))
    p.add_argument('--sim',nargs=3,metavar=('S15','S30','S45'))
    p.add_argument('--eval',type=Path);p.add_argument('--out',type=Path,default=Path('runs/audits/manifest_audit.json'))
    a=p.parse_args()
    if not a.human and not a.sim:p.error('Specify --human and/or --sim 3 JSON files')
    results={}
    for mode,files in [('human',a.human),('sim',a.sim)]:
        if files:results[mode]=audit(dict(zip(('15','30','45'),map(Path,files))),a.eval)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(results,ensure_ascii=False,indent=2))
    print(json.dumps({k:v['nesting'] for k,v in results.items()},indent=2))
    print('Saved',a.out)
if __name__=='__main__':main()
