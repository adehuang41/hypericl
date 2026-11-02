"""Training budget math reflecting current paired-trainer drop_last/accumulation semantics.

The current trainer does: micro_steps=floor(N / micro_batch),
optimizer_steps_per_epoch=floor(micro_steps / accum_steps).
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class UpdateBudget:
    samples: int
    epochs: int
    micro_batch: int
    grad_accum: int
    micro_steps_per_epoch: int
    updates_per_epoch: int
    total_updates: int
    effective_batch: int
    distinct_samples_used_per_epoch: int
    samples_discarded_per_epoch: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calculate_budget(samples: int, epochs: int, micro_batch: int, grad_accum: int = 1) -> UpdateBudget:
    if samples < 0 or epochs < 0 or micro_batch < 1 or grad_accum < 1:
        raise ValueError("Require samples/epochs>=0 and batch/accum>=1")
    micro_steps = samples // micro_batch
    update_steps = micro_steps // grad_accum
    effective = micro_batch * grad_accum
    used = update_steps * effective
    return UpdateBudget(samples, epochs, micro_batch, grad_accum, micro_steps,
                        update_steps, epochs * update_steps, effective,
                        used, samples - used)


def compare_budgets(sample_counts: dict[str, int], epochs: int, batch_size: int,
                    grad_accum: int = 1) -> dict[str, dict[str, Any]]:
    return {str(k):calculate_budget(int(v), epochs, batch_size, grad_accum).to_dict()
            for k,v in sample_counts.items()}
