"""Stage-aware input contract. Pure Python; no model or dataset imports.

Use at the start of a training job. Optional auxiliary losses are reported as
unavailable rather than pretending that nonzero loss coefficients activate them.
"""
from __future__ import annotations
from collections.abc import Mapping


def audit_batch(batch: Mapping, stage: str, *, human_cache_ready: bool = False,
                require_world: bool = False, require_cross_domain: bool = False,
                require_progress: bool = False, strict: bool = False) -> dict:
    if stage not in 'ABCDE' or len(stage)!=1:
        raise ValueError(f'Unknown stage: {stage}')
    has_robot = 'robot_obs' in batch and 'robot_actions' in batch
    has_prompt = 'human_video' in batch or 'prompt_video' in batch or bool(human_cache_ready)
    has_world = 'robot_next_obs' in batch
    has_domain = 'robot_video' in batch
    has_progress = ('robot_progress' in batch or
                    ('robot_frame_index' in batch and 'robot_episode_length' in batch))
    report = {
        'stage': stage,
        'control_inputs': has_robot,
        'human_prompt_available': has_prompt,
        'world_loss_eligible': has_world,
        'cross_domain_loss_eligible': has_domain and has_prompt,
        'progress_alignment_eligible': has_progress and has_prompt,
        'optional_absent': [key for key,ok in (
            ('robot_next_obs',has_world),('robot_video',has_domain),
            ('robot_progress or index/length',has_progress)) if not ok],
    }
    missing = []
    if not has_robot: missing.append('robot_obs + robot_actions')
    if stage in 'CDE' and not has_prompt:missing.append('human_video/prompt_video or attached DINO cache')
    if require_world and not has_world:missing.append('robot_next_obs')
    if require_cross_domain and not has_domain:missing.append('robot_video')
    if require_progress and not has_progress:missing.append('robot_progress or index/length')
    report['blocking_errors'] = missing
    if strict and missing:
        raise ValueError(f'Batch contract violation at stage {stage}: {missing}')
    return report
