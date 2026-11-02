#!/usr/bin/env python3
"""Compare task-expert Gram spectra, optionally actual Stage-D atom projections.

No project import. Each Stage-B checkpoint is loaded one at a time.
Default safe torch deserialization; allow unsafe only with --trusted-checkpoint
for files you personally created. Results use distinct paths per task count.
"""
from __future__ import annotations
import argparse
import csv
import gc
import json
import math
from pathlib import Path
import re
import torch


def _kv(vals: list[str]) -> dict[int, Path]:
    d = {}
    for v in vals:
        k, path = v.split("=", 1)
        k = int(k)
        if k in d:
            raise ValueError(f"Duplicate task-count {k}")
        d[k] = Path(path)
    return d


def _state(path: Path, trusted: bool):
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=not trusted)
    sd = ck.get("agent_state_dict", ck)
    if not isinstance(sd, dict):
        raise ValueError(f"{path}: missing state dict")
    return sd


def _layer_module(key: str) -> str | None:
    if key.startswith("in__"):
        return "target.dit." + key[len("in__"):]
    if key.startswith("fin__"):
        return "target.dit.f_" + key[len("fin__"):]
    m = re.fullmatch(r"b(\d+)__(.+)", key)
    if m:
        return f"target.dit.blocks.{int(m[1])-1}.{m[2]}"
    return None


@torch.no_grad()
def _project_ratio(A, B, P, Q):
    """Optimal linear projection of training experts onto trained, rank-limited atoms.

    This is a parameter-space upper bound on the video compiler, not actual task SR.
    """
    A, B, P, Q = (t.detach().to(torch.float64) for t in (A, B, P, Q))
    if A.ndim != 3 or B.ndim != 3 or P.ndim != 3 or Q.ndim != 3:
        raise ValueError("Unexpected tensor dimensions")
    if A.shape[2] != Q.shape[1] or B.shape[1] != P.shape[2] or P.shape[0] != Q.shape[0]:
        raise ValueError("Expert / atom shape mismatch")
    X = torch.bmm(B, A).flatten(1) / math.sqrt(A.shape[1])
    atoms = torch.einsum("mro,mir->moi", P, Q).flatten(1)
    xx = float(X.square().sum())
    if xx == 0 or float(atoms.square().sum()) == 0:
        return 0.0
    G = atoms @ atoms.T
    cross = X @ atoms.T
    captured = ((cross @ torch.linalg.pinv(G, rtol=1e-9)) * cross).sum()
    return float((captured / xx).clamp(0, 1))


@torch.no_grad()
def analyze_bank(sd: dict, top_ks: list[int], atoms_sd: dict | None = None):
    A = {m[1]: v for k,v in sd.items() if (m := re.fullmatch(r"bank\.A\.(.+)", k))}
    B = {m[1]: v for k,v in sd.items() if (m := re.fullmatch(r"bank\.B\.(.+)", k))}
    result = []
    for key in sorted(A.keys() & B.keys()):
        a,b = A[key].to(torch.float64), B[key].to(torch.float64)
        if a.shape[0] != b.shape[0] or a.shape[1] != b.shape[2]:
            continue
        bb = torch.einsum('nor,mos->nmrs',b,b)
        aa = torch.einsum('nri,msi->nmrs',a,a)
        gram = ((bb*aa).sum((-1,-2))/a.shape[1])
        gram = (gram+gram.T)*.5
        vals = torch.linalg.eigvalsh(gram).flip(0).clamp_min(0)
        energy = float(vals.sum())
        ratio = vals / energy if energy > 0 else torch.zeros_like(vals)
        active = int((b.square().sum((1,2)) > 1e-18).sum())
        rec = {'layer':key, 'n_bank_slots':int(a.shape[0]),'active_experts':active,
               'expert_energy':energy,
               'effective_rank':float(torch.exp(-(ratio*ratio.clamp_min(1e-40).log()).sum())) if energy else 0}
        for k in top_ks:
            rec[f'ideal_top{k}'] = float(ratio[:k].sum()) if energy else None
        if atoms_sd is not None:
            prefix = _layer_module(key)
            if prefix and f'{prefix}.atom_P' in atoms_sd and f'{prefix}.atom_Q' in atoms_sd:
                try:
                    rec['actual_atom_projection'] = _project_ratio(a,b, atoms_sd[prefix+'.atom_P'],atoms_sd[prefix+'.atom_Q'])
                    rec['n_actual_atoms'] = int(atoms_sd[prefix+'.atom_P'].shape[0])
                except (ValueError,RuntimeError) as e:
                    rec['projection_error'] = str(e)
        result.append(rec)
    return result


def _summary(rows:list[dict], task_count:int, top_ks:list[int]):
    out={'train_tasks':task_count,'layers':len(rows),
         'median_active_experts': None,
         'description':'Uncentered Gram energy; no bias deltas; trained-task coverage only'}
    if not rows:
        return out
    out['median_active_experts']=sorted(r['active_experts'] for r in rows)[len(rows)//2]
    for k in top_ks:
        vals = [r[f'ideal_top{k}'] for r in rows if r.get(f'ideal_top{k}') is not None]
        if vals:
            vs=sorted(vals)
            out[f'ideal_top{k}_median']=vs[len(vs)//2] if len(vs)%2 else (vs[len(vs)//2-1]+vs[len(vs)//2])/2
            out[f'ideal_top{k}_min']=vs[0]
            out[f'ideal_top{k}_max']=vs[-1]
    pr=[r['actual_atom_projection'] for r in rows if 'actual_atom_projection' in r]
    if pr:
        ps=sorted(pr)
        out['actual_projection_median']=ps[len(ps)//2] if len(ps)%2 else (ps[len(ps)//2-1]+ps[len(ps)//2])/2
        out['actual_projection_layers']=len(ps)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bank',action='append',required=True,help='Repeat: --bank 15=path/to/scratch_B/final_model.pt')
    p.add_argument('--atoms',action='append',default=[],help='Optional: Stage D checkpoints, 15=...')
    p.add_argument('--top-k',default='4,8,16,32')
    p.add_argument('--out-dir',type=Path,default=Path('runs/audits/bank_comparison'))
    p.add_argument('--trusted-checkpoint',action='store_true',help='Allow pickle for your OWN trusted checkpoint only')
    args=p.parse_args()
    banks=_kv(args.bank); atoms=_kv(args.atoms)
    ks=[int(s) for s in args.top_k.split(',')]
    args.out_dir.mkdir(parents=True,exist_ok=True)
    summaries=[]; all_rows=[]
    for n, bp in sorted(banks.items()):
        bank_sd=_state(bp,args.trusted_checkpoint)
        atom_sd=_state(atoms[n],args.trusted_checkpoint) if n in atoms else None
        rows=analyze_bank(bank_sd,ks,atom_sd)
        if not rows:raise ValueError(f'{bp}: no paired bank.A/B factors')
        for row in rows:row['train_tasks']=n
        summary=_summary(rows,n,ks)
        summaries.append(summary);all_rows.extend(rows)
        (args.out_dir/f'bank_{n}.json').write_text(json.dumps({'checkpoint':str(bp),
            'atom_checkpoint':str(atoms.get(n)) if n in atoms else None,
            'rows':rows,'summary':summary},indent=2))
        print(n, 'layers',len(rows),'ideal_top16_median',summary.get('ideal_top16_median'),
              'actual_atom_projection_median',summary.get('actual_projection_median'))
        del bank_sd,atom_sd
        gc.collect()
    for name,rows in [('layers.csv',all_rows),('summary.csv',summaries)]:
        fields=sorted({k for r in rows for k in r})
        with (args.out_dir/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    (args.out_dir/'summary.json').write_text(json.dumps(summaries,indent=2))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,5))
        for k in ks:
            ax.plot([r['train_tasks'] for r in summaries],
                    [100*r.get(f'ideal_top{k}_median',float('nan')) for r in summaries],
                    marker='o',label=f'Ideal top-{k} (median)')
        if any('actual_projection_median' in r for r in summaries):
            ax.plot([r['train_tasks'] for r in summaries],
                    [100*r.get('actual_projection_median',float('nan')) for r in summaries],
                    marker='s',linewidth=2.5,label='Stage D trained atom span')
        ax.set_ylim(0,105);ax.set_xlabel('Training tasks');ax.set_ylabel('Expert delta energy captured (%)')
        ax.set_xticks([r['train_tasks'] for r in summaries]);ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(args.out_dir/'bank_coverage.png',dpi=175)
        plt.close(fig)
    except ImportError:
        print('matplotlib unavailable: skipping bank_coverage.png')
    print('Saved all results to',args.out_dir)
    print('NOTE: This is uncentered trained-task expert energy; not generalization SR or exact rank-8 atom reconstruction ceiling.')


if __name__=='__main__':main()
