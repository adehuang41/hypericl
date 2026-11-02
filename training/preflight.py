"""Live training preflight helper; no checkpoint mutation.

Integration after constructing agent and fetching a single batch:
    from ...training.preflight import summarize_preflight
    print(summarize_preflight(agent, batch, stage))
"""
from __future__ import annotations
import json
from .contracts import audit_batch


def summarize_preflight(agent, batch, stage: str) -> str:
    report = audit_batch(batch, stage, human_cache_ready=getattr(agent, 'dino_feature_cache', None) is not None)
    report['trainable_parameter_count'] = sum(p.numel() for p in agent.parameters() if p.requires_grad)
    report['trainable_modules'] = {
        name:sum(p.numel() for p in module.parameters() if p.requires_grad)
        for name,module in agent.named_children()
    }
    report['bank_ready'] = bool(getattr(agent, 'bank_ready', False))
    report['registry_tasks'] = list(getattr(getattr(agent,'registry',None),'ids',[]))
    return json.dumps(report, ensure_ascii=False, indent=2)
