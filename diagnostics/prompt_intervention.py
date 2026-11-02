"""Intervention helper called from a loaded agent/eval runner (does not load checkpoint).

Example:
    from hypericl_cleanup_kit.diagnostics.prompt_intervention import compare_prompts
    result=compare_prompts(agent, obs, {'correct': video1, 'wrong': video2}, seed=123)

This compares predictions using the EXACT SAME sampled action noise, but does not
measure task success: run environment rollouts for that. Disable online TTT/feedback
for this isolated prompt-sensitivity check (automatically restored).
"""
from __future__ import annotations
import torch


def compare_prompts(agent, robot_obs, videos, seed=42):
    if not videos or len(videos)<2:
        raise ValueError('Need at least two named prompt videos')
    if getattr(agent,'training',False):
        raise ValueError('Call agent.eval() before compare_prompts')
    cuda_devices=[]
    if torch.cuda.is_available() and str(agent.device).startswith('cuda'):
        device=torch.device(agent.device)
        cuda_devices=[torch.cuda.current_device() if device.index is None else device.index]
    args=agent.args
    original_steps=args.ttt_steps_eval
    original_updates=args.state_update_every
    outputs={}
    try:
        args.ttt_steps_eval=0
        args.state_update_every=0
        with torch.random.fork_rng(devices=cuda_devices, enabled=True):
            with torch.no_grad():
                for name,video in videos.items():
                    torch.manual_seed(seed)
                    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
                    agent.clear_cache()
                    agent.prepare_for_eval(video,robot_obs)
                    outputs[name]={'action':agent.get_action(robot_obs).detach().float().cpu(),
                                   'skill':agent._cache['S'].detach().float().cpu()}
    finally:
        args.ttt_steps_eval=original_steps
        args.state_update_every=original_updates
        agent.clear_cache()
    names=list(outputs)
    ref=outputs[names[0]]
    comparisons={}
    for name in names[1:]:
        comp=outputs[name]
        comparisons[name]={'action_l2_mean':float((ref['action']-comp['action']).square().mean().sqrt()),
                           'skill_l2_mean':float((ref['skill']-comp['skill']).square().mean().sqrt())}
    return {'reference':names[0], 'comparisons':comparisons,
            'warning':'Action/skill sensitivity does not imply task-semantic correctness. Pair with goal probes and success.'}
