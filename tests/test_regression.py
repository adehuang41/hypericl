"""Run from repo root with: pytest -q hypericl_cleanup_kit/tests/test_regression.py
(or copy kit to repo root). These tests expect apply_safe_fixes.py --apply.
"""
import sys
from pathlib import Path
import pytest

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))

def test_residual_receives_gradient_after_fix():
    torch=pytest.importorskip('torch')
    from examples.baselines.hypericl.modules.hyper_compiler import HyperDecoder
    from examples.baselines.hypericl.modules.lora_dit import LayerSpec, LoRALinear
    torch.manual_seed(7)
    sp=LayerSpec(name='probe',in_f=8,out_f=8,rank=2,block=0,gen_bias=False)
    decoder=HyperDecoder([sp],d=16,K=2,n_atoms=4,trunk_dim=8,use_manifold=False,use_residual=True)
    layer=LoRALinear(8,8,'probe',rank=2,block=0,n_atoms=4)
    P=decoder(torch.randn(4,1,16))
    A,B=P['probe']['A'],P['probe']['B']
    # Always zero initial delta, but only one factor should be exactly zero.
    assert torch.allclose(B,torch.zeros_like(B))
    assert torch.count_nonzero(A).item()>0
    assert torch.count_nonzero(torch.bmm(B,A)).item()==0
    loss=(layer(torch.randn(4,3,8),P) - torch.randn(4,3,8)).square().mean()
    loss.backward()
    key=decoder._res_key['probe']
    grad=decoder.res_head[key].weight.grad
    assert grad is not None and torch.count_nonzero(grad).item()>0


def test_legacy_residual_migration_is_output_preserving():
    torch=pytest.importorskip('torch')
    from examples.baselines.hypericl.modules.hyper_compiler import HyperDecoder
    from examples.baselines.hypericl.modules.lora_dit import LayerSpec
    sp=LayerSpec('probe',8,8,2,0,False)
    dec=HyperDecoder([sp],d=16,K=2,n_atoms=4,trunk_dim=8,use_manifold=False,use_residual=True)
    with torch.no_grad():
        for head in dec.res_head.values():
            head.weight.zero_();head.bias.zero_()
    S=torch.randn(2,1,16)
    before=dec(S)['probe']; n=dec.revive_zero_residual_heads();after=dec(S)['probe']
    assert n==1
    assert torch.count_nonzero(before['A']).item()==0
    assert torch.count_nonzero(after['A']).item()>0
    assert torch.count_nonzero(after['B']).item()==0
    assert torch.allclose(before['B']@before['A'],after['B']@after['A'])
    assert dec.revive_zero_residual_heads()==0  # idempotent


def test_stage_E_does_not_reinitialize_bank_atoms():
    path=REPO/'examples/baselines/hypericl/train_hypericl_imitator.py'
    s=path.read_text(encoding='utf-8')
    assert 'args.stage == "D" and args.init_dict_from_bank' in s
    assert 'args.stage in ("D", "E") and args.init_dict_from_bank' not in s


def test_self_prompt_stage_E_preserves_D_atoms():
    path = REPO/'examples/baselines/hypericl/train_hypericl_self_prompt.py'
    if not path.exists():
        pytest.skip('self-prompt trainer not part of this repository')
    s = path.read_text(encoding='utf-8')
    assert 'args.stage == "D" and args.init_dict_from_bank' in s
    assert 'args.stage in ("D", "E") and args.init_dict_from_bank' not in s
    assert 'agent.compiler.D.revive_zero_residual_heads()' in s
