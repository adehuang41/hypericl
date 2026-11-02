"""DINO patch-token cache for generic self-prompt datasets.

This intentionally reuses ``DinoClipFeatureCache`` storage but does not rely on
HumanVideoDataset naming such as ``human_dataset``/``task_to_human_indices``.
The cache key is the generic ``prompt_id`` exposed by SelfPromptCollectionDataset.
"""

from __future__ import annotations

import random
from typing import Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .dino_feature_cache import DinoClipFeatureCache


class _PromptCacheDataset(Dataset):
    def __init__(self, self_prompt_dataset, jobs: Sequence[Tuple[str, int]]):
        self.dataset = self_prompt_dataset
        self.jobs = list(jobs)

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, idx):
        prompt_id, slot = self.jobs[idx]
        item = self.dataset.get_prompt_for_cache(prompt_id)
        return {
            "prompt_id": prompt_id,
            "slot": int(slot),
            "episode_idx": int(item.get("episode_idx", -1)),
            "video": item["video"],
        }


def _worker_init(worker_id: int):
    seed = 27183 + int(worker_id)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    try:
        import cv2
        cv2.setNumThreads(0)
    except Exception:
        pass


def _collate(batch):
    return {
        "prompt_id": [x["prompt_id"] for x in batch],
        "slot": [int(x["slot"]) for x in batch],
        "episode_idx": [int(x["episode_idx"]) for x in batch],
        "video": torch.stack([x["video"] for x in batch]),
    }


def setup_self_prompt_dino_cache(tokenizer, dataset, device: torch.device, args):
    clips_per_prompt = max(int(args.n_support), int(args.self_prompt_dino_clips_per_prompt))
    cache = DinoClipFeatureCache(
        args.self_prompt_dino_cache_root,
        backend=args.tokenizer_backend,
        model_name=args.hf_model_name,
        num_frames=args.frozen_backbone_num_frames,
        seq_patches=args.frozen_backbone_seq_patches,
        feat_dim=args.feat_dim,
        image_size=args.image_size[0],
        clips_per_repo=clips_per_prompt,
        preload_to_memory=args.dino_cache_preload_to_memory,
        pin_memory=args.dino_cache_pin_memory,
        verbose=True,
    )
    if args.dino_cache_recompute:
        print("[SelfPromptDinoCache] recompute=True: clearing cache")
        cache.clear()

    prompt_ids = dataset.prompt_ids
    jobs = [
        (pid, slot)
        for pid in prompt_ids
        for slot in range(clips_per_prompt)
        if not cache.has_slot(pid, slot)
    ]
    print(
        f"[SelfPromptDinoCache] prompts={len(prompt_ids)}, clips/prompt={clips_per_prompt}, "
        f"cached={cache.num_clips}, missing={len(jobs)}"
    )
    if not jobs:
        return cache

    dataset.set_prompt_cache_mode(True)
    ds = _PromptCacheDataset(dataset, jobs)
    nw = min(max(0, int(args.dino_cache_num_workers)), len(ds))
    kwargs = dict(
        dataset=ds,
        batch_size=max(1, int(args.dino_cache_batch_size)),
        shuffle=False,
        num_workers=nw,
        collate_fn=_collate,
        pin_memory=True,
        drop_last=False,
    )
    if nw > 0:
        kwargs.update(persistent_workers=False, prefetch_factor=2, worker_init_fn=_worker_init)
    loader = DataLoader(**kwargs)

    tokenizer.eval()
    try:
        with torch.no_grad():
            for batch in tqdm(loader, desc="[SelfPromptDinoCache] patch tokens"):
                video = batch["video"].to(device, non_blocking=True)
                amp = bool(args.dino_cache_bf16 and device.type == "cuda")
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                    tok = tokenizer(video)
                tok = tok.detach().cpu()
                for i, (pid, slot) in enumerate(zip(batch["prompt_id"], batch["slot"])):
                    cache.put(pid, slot, tok[i])
                cache.flush()
    finally:
        dataset.set_prompt_cache_mode(False)

    print(f"[SelfPromptDinoCache] complete: {cache.num_clips} clips / {cache.num_repos} prompts")
    return cache
