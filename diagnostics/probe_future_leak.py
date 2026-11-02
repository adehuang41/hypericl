#!/usr/bin/env python3
"""Diagnose bidirectional leakage in frame_g[t] of VideoProgramEncoder."""
import argparse,sys
from pathlib import Path
import torch


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True)
    args=ap.parse_args();sys.path.insert(0,str(args.repo.resolve()))
    from examples.baselines.hypericl.modules.video_program_encoder import VideoProgramEncoder
    torch.manual_seed(11)
    model=VideoProgramEncoder(feat_dim=8,d=16,d_prog=8,d_emb=8,K=2,n_pool=2,layers=1,nhead=4,max_frames=8)
    token=torch.randn(1,4,3,8,requires_grad=True)
    frame0=model(token)['frame_g'][:,0].sum()
    grad=torch.autograd.grad(frame0,token)[0]
    print('|| d frame_g[0] / d future tokens[3] || =',float(grad[:,3].norm()))
    print('A positive gradient demonstrates that frame_g[0] can use future frames.')
    print('This does not prohibit bidirectional video understanding; it invalidates the causal interpretation of the auxiliary prediction loss.')

if __name__=='__main__':main()
