"""Minimal attachable monitors for a real training step; no extra model construction.

Usage in train_hypericl_imitator.py after loss.backward(), before optimizer.step():

    from hypericl_cleanup_kit.diagnostics.train_health import gradient_health, batch_flags
    if global_step % args.log_freq == 0:
        metrics.update(gradient_health(agent))
        metrics.update(batch_flags(batch))

Use only at logging cadence: .item() forces GPU synchronization.
"""
from __future__ import annotations
import torch


def gradient_health(agent):
    groups = {'video_E': getattr(agent,'E',None),
              'compiler_D': getattr(getattr(agent,'compiler',None),'D',None),
              'compiler_T': getattr(getattr(agent,'compiler',None),'T',None),
              'world': getattr(agent,'wm',None), 'progress':getattr(agent,'prog_head',None),
              'target':getattr(agent,'target',None)}
    out={}
    for name, module in groups.items():
        if module is None:continue
        grad_params=[p for p in module.parameters() if p.requires_grad]
        grads=[p.grad for p in grad_params if p.grad is not None]
        if not grad_params:continue
        out[f'health/{name}_grad_coverage']=len(grads)/len(grad_params)
        if grads:
            # Sum of individual squared norm, scalarizes only once.
            gsum=sum((g.detach().float().square().sum() for g in grads))
            out[f'health/{name}_grad_norm']=float(gsum.sqrt().item())
    for key,head in getattr(getattr(getattr(agent,'compiler',None),'D',None),'res_head',{}).items():
        if head.weight.grad is not None:
            out[f'health/residual_{key}_grad_norm']=float(head.weight.grad.detach().norm().item())
    return out


def batch_flags(batch):
    progress = 'robot_progress' in batch or {'robot_frame_index','robot_episode_length'}.issubset(batch)
    return {'health/world_supervision_present':float('robot_next_obs' in batch),
            'health/robot_video_present':float('robot_video' in batch),
            'health/progress_supervision_present':float(progress),
            'health/demo_present':float('human_video' in batch or 'prompt_video' in batch)}
