"""Separate, source-agnostic self-prompt pretraining entry point for HyperICL.

This is intentionally NOT a mixed/paired dataset wrapper. The existing
``train_hypericl_imitator.py`` remains the paired human->sim/robot training path.
This script is the self-prompt paradigm:

    prompt clip from trajectory E
    + query observation from trajectory E
    + future action chunk from trajectory E

AgiBot is only one source adapter. Additional LeRobot-v3 robot datasets can be
added in JSON, and prompt-only ego/human video can contribute to Stage C without
changing this trainer.

Checkpoint semantics are reused directly from the user's paired trainer:
* --init-from   : cross-stage initialisation
* --resume-from : same-stage model+optimizer+scheduler+epoch/global_step+RNG
"""
from __future__ import annotations

import inspect
import json
import math
import random
import time
from functools import partial
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.optim as optim
import tyro
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from examples.baselines.lerobot_dataset.lerobot_self_prompt_dataset import (
    WeightedSourceBatchSampler,
    build_self_prompt_collection,
    collate_self_prompt_batch,
)

from .agent import HyperICLAgent
from .self_prompt_config import SelfPromptHyperICLArgs
from .train_hypericl_imitator import (
    _init_dataloader_worker,
    init_wandb,
    load_into,
    restore_training_state,
    save_checkpoint,
    scalar_metrics,
)


def build_self_prompt_dataloader(args: SelfPromptHyperICLArgs):
    # Read once before agent construction so canonical dimensions become part of
    # the model architecture/checkpoint and are transferable to paired training.
    dataset, spec = build_self_prompt_collection(
        args.self_prompt_config_file,
        stage=args.stage,
        image_size=args.image_size,
        horizon=args.pred_horizon,
        obs_horizon=args.obs_horizon,
        prompt_num_frames=args.frozen_backbone_num_frames,
    )
    args.state_dim = int(spec.canonical_state_dim)
    args.action_dim = int(spec.canonical_action_dim)

    # Stages A/B never consume prompt video. Disable prompt decoding BEFORE
    # DataLoader workers are spawned; otherwise every control sample needlessly
    # decodes prompt_num_frames extra frames (10 by default).
    if args.stage in ("A", "B"):
        dataset.set_skip_prompt_video(True)
        print("[self-prompt] stage A/B: prompt-video decoding disabled")

    if args.self_prompt_steps_per_epoch > 0:
        steps = int(args.self_prompt_steps_per_epoch)
    else:
        steps = max(1, math.ceil(len(dataset) / max(1, args.batch_size)))

    sampler = WeightedSourceBatchSampler(
        dataset,
        batch_size=args.batch_size,
        steps_per_epoch=steps,
        seed=args.seed,
    )
    kwargs = dict(
        dataset=dataset,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=collate_self_prompt_batch,
        pin_memory=args.pin_memory,
    )
    if args.num_workers > 0:
        kwargs["persistent_workers"] = args.persistent_workers
        kwargs["prefetch_factor"] = max(1, args.prefetch_factor)
        kwargs["worker_init_fn"] = partial(
            _init_dataloader_worker, torch_threads=args.worker_torch_threads
        )
        mp_context = args.multiprocessing_context.strip().lower()
        if mp_context not in ("", "none", "default"):
            kwargs["multiprocessing_context"] = mp_context
        if "in_order" in inspect.signature(DataLoader).parameters:
            kwargs["in_order"] = args.dataloader_in_order

    print("[self-prompt] dataset summary:")
    print(json.dumps(dataset.summary(), indent=2, ensure_ascii=False))
    print(
        f"[self-prompt] steps/epoch={steps}, batch={args.batch_size}, "
        f"state_dim={args.state_dim}, action_dim={args.action_dim}"
    )
    return DataLoader(**kwargs), sampler, dataset


def main():
    args = tyro.cli(SelfPromptHyperICLArgs)
    if args.init_from and args.resume_from:
        raise ValueError("--init-from and --resume-from are mutually exclusive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")

    # Build data first because self-prompt collection owns the canonical control dims.
    dataloader, sampler, self_prompt_dataset = build_self_prompt_dataloader(args)

    run_name = args.exp_name or f"hypericl_self_prompt_{args.target}_{args.stage}__seed_{args.seed}__{int(time.time())}"
    log_dir = Path("runs") / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(log_dir))
    wandb_run = init_wandb(args, run_name, log_dir)

    agent = HyperICLAgent(args, device)
    resume_ck = None
    if args.resume_from:
        resume_ck = load_into(agent, args.resume_from, device, for_resume=True)
        agent.set_stage(args.stage)
    elif args.init_from:
        load_into(agent, args.init_from, device, for_resume=False)
        agent.set_stage(args.stage)

    # New-stage dictionary init only; never overwrite trained atoms on resume.
    if (not args.resume_from) and args.stage in ("D", "E") and args.init_dict_from_bank and agent.bank_ready:
        with torch.no_grad():
            ev = agent.bank.explained_variance(args.n_atoms)
            if ev:
                print(
                    f"[expert bank] mean explained variance by {args.n_atoms} atoms: "
                    f"{np.mean(list(ev.values())):.3f}"
                )
            agent.compiler.D.init_atoms_from_bank(agent.target, agent.bank)
        print("[expert bank] manifold atoms initialised from expert SVD")
    elif args.stage in ("D", "E") and not agent.bank_ready:
        print("[warning] no expert bank loaded -> parameter/function teacher losses are OFF")

    # Generic prompt-id cache; no HumanVideoDataset compatibility aliases involved.
    if args.stage in ("C", "D", "E") and args.dino_cache_enabled:
        from .modules.self_prompt_dino_cache import setup_self_prompt_dino_cache
        cache = setup_self_prompt_dino_cache(agent.tokenizer, self_prompt_dataset, device, args)
        agent.set_dino_feature_cache(cache)
        if args.dino_cache_skip_human_video:
            self_prompt_dataset.set_skip_prompt_video(True)
            print("[SelfPromptDinoCache] online prompt decode disabled for training batches")

    rep = agent.trainable_report()
    print("trainable parameters (M):", json.dumps({k: round(v, 3) for k, v in rep.items()}, ensure_ascii=False))
    writer.add_text("trainable_params", json.dumps(rep))
    if wandb_run is not None:
        for k, v in rep.items():
            wandb_run.summary[f"params/{k}"] = float(v)

    params = [p for p in agent.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(dataloader)
    total_steps = args.total_epochs * steps_per_epoch
    sched = optim.lr_scheduler.CosineAnnealingLR(optimizer, max(total_steps, 1))

    start_epoch = 0
    global_step = 0
    if resume_ck is not None:
        start_epoch, global_step = restore_training_state(
            resume_ck, optimizer, sched, args, steps_per_epoch
        )
        print(
            f"[resume] {args.resume_from}: start_epoch={start_epoch}/{args.total_epochs}, "
            f"global_step={global_step}, lr={optimizer.param_groups[0]['lr']:.8g}"
        )

    last_completed_epoch = start_epoch - 1
    for epoch in range(start_epoch, args.total_epochs):
        sampler.set_epoch(epoch)
        agent.train()
        agent.tokenizer.eval()
        if args.target == "vla":
            agent.target.policy.eval()

        pbar = tqdm(dataloader, desc=f"[self-prompt/{args.target}/{args.stage}] epoch {epoch}")
        previous_step_end = time.perf_counter()
        wait_sum = wait_max = 0.0
        wait_count = 0

        for batch in pbar:
            data_wait = time.perf_counter() - previous_step_end
            wait_sum += data_wait
            wait_max = max(wait_max, data_wait)
            wait_count += 1

            out = agent.compute_loss(batch)
            loss = out["loss"]
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                previous_step_end = time.perf_counter()
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in params if p.grad is not None], args.grad_clip
            )
            optimizer.step()
            sched.step()
            agent.update_ema()

            if global_step % args.log_freq == 0:
                metrics = scalar_metrics(out)
                metrics["train/lr"] = float(optimizer.param_groups[0]["lr"])
                metrics["train/grad_norm"] = float(grad_norm)
                metrics["train/epoch"] = float(epoch)
                if args.profile_dataloader and wait_count:
                    metrics["perf/data_wait_last_s"] = float(data_wait)
                    metrics["perf/data_wait_avg_s"] = float(wait_sum / wait_count)
                    metrics["perf/data_wait_max_s"] = float(wait_max)
                for k, v in metrics.items():
                    writer.add_scalar(k, v, global_step)
                if wandb_run is not None:
                    wandb_run.log(metrics, step=global_step)
                postfix = {
                    k: f"{float(v):.4f}" for k, v in out.items()
                    if k in ("loss", "fm", "future", "prog", "param", "func")
                }
                if args.profile_dataloader and wait_count:
                    postfix["wait_avg"] = f"{wait_sum / wait_count:.3f}s"
                    postfix["wait_max"] = f"{wait_max:.3f}s"
                pbar.set_postfix(postfix)
                wait_sum = wait_max = 0.0
                wait_count = 0

            global_step += 1
            previous_step_end = time.perf_counter()

        last_completed_epoch = epoch
        completed_epochs = epoch + 1
        ckpt_dir = log_dir / "checkpoints"
        if args.self_prompt_save_latest:
            save_checkpoint(
                str(ckpt_dir / "latest.pt"), agent, optimizer, sched, args,
                epoch, global_step, steps_per_epoch
            )
        if args.save_epoch_freq > 0 and completed_epochs % args.save_epoch_freq == 0:
            save_checkpoint(
                str(ckpt_dir / f"epoch_{completed_epochs}.pt"), agent, optimizer, sched, args,
                epoch, global_step, steps_per_epoch
            )

    final_ckpt = log_dir / "checkpoints" / "final_model.pt"
    save_checkpoint(
        str(final_ckpt), agent, optimizer, sched, args,
        last_completed_epoch, global_step, steps_per_epoch
    )
    writer.close()
    if wandb_run is not None:
        wandb_run.summary["train/global_steps"] = global_step
        wandb_run.summary["checkpoint/final"] = str(final_ckpt)
        wandb_run.finish()


if __name__ == "__main__":
    main()
