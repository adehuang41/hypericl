#!/usr/bin/env python3
"""CPU probe of generated residual LoRA gradients, using the repository's actual modules.
No dataset/model checkpoint needed. This is a diagnostic, not a training result.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import torch
import torch.nn.functional as F


def trial(HyperDecoder, LayerSpec, LoRALinear, repaired=False):
    torch.manual_seed(126)
    spec = LayerSpec(name="probe", in_f=8, out_f=8, rank=2, block=0, gen_bias=False)
    dec = HyperDecoder([spec], d=16, K=2, n_atoms=4, trunk_dim=8,
                       use_manifold=False, use_residual=True, share_res_heads=False)
    if repaired:
        with torch.no_grad():
            head = dec.res_head[dec._res_key[spec.name]]
            head.weight.zero_(); head.bias.zero_()
            n_a = spec.rank * spec.in_f
            torch.nn.init.normal_(head.weight[:n_a], std=0.002)
            torch.nn.init.normal_(head.bias[:n_a], std=0.002)
    layer = LoRALinear(8, 8, spec.name, rank=2, block=0, n_atoms=4)
    S = torch.randn(3, 1, 16)
    P = dec(S)
    A, B = P[spec.name]['A'], P[spec.name]['B']
    A.retain_grad(); B.retain_grad()
    x = torch.randn(3, 5, 8)
    y = torch.randn(3, 5, 8)
    loss = F.mse_loss(layer(x, P), y)
    loss.backward()
    head = dec.res_head[dec._res_key[spec.name]]
    return dict(loss=float(loss.detach()), A_norm=float(A.detach().norm()), B_norm=float(B.detach().norm()),
                grad_A=float(A.grad.norm()), grad_B=float(B.grad.norm()),
                head_weight_grad=float(head.weight.grad.norm()) if head.weight.grad is not None else None)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo', required=True, type=Path)
    args=ap.parse_args()
    sys.path.insert(0,str(args.repo.resolve()))
    from examples.baselines.hypericl.modules.hyper_compiler import HyperDecoder
    from examples.baselines.hypericl.modules.lora_dit import LayerSpec, LoRALinear
    print('CURRENT:',trial(HyperDecoder, LayerSpec, LoRALinear))
    print('A-nonzero/B-zero control:',trial(HyperDecoder, LayerSpec, LoRALinear, repaired=True))
    print('Compare grad_B and head_weight_grad: should be positive in the control.')

if __name__ == '__main__':main()
