"""Focused CPU-only tests for v2 budget math, contracts, manifests, source audits."""
from __future__ import annotations
import importlib.util,json,sys
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'drop_in'))
from training.budget import calculate_budget
from training.contracts import audit_batch


def _load(rel):
    p=ROOT/rel
    spec=importlib.util.spec_from_file_location(p.stem,p)
    module=importlib.util.module_from_spec(spec)
    sys.modules[p.stem]=module
    spec.loader.exec_module(module)
    return module


def test_budget_with_accum_and_discard():
    b=calculate_budget(103,10,16,2)
    assert b.micro_steps_per_epoch==6
    assert b.updates_per_epoch==3
    assert b.total_updates==30
    assert b.distinct_samples_used_per_epoch==96
    assert b.samples_discarded_per_epoch==7


def test_contract_gates():
    batch={'robot_obs':{},'robot_actions':object(),'human_video':object()}
    x=audit_batch(batch,'D')
    assert x['control_inputs'] and x['human_prompt_available']
    assert not x['world_loss_eligible'] and not x['progress_alignment_eligible']
    with pytest.raises(ValueError):audit_batch(batch,'D',require_world=True,strict=True)
    batch.update(robot_next_obs={},robot_progress=0.5,robot_video=object())
    y=audit_batch(batch,'D',require_world=True,require_cross_domain=True,require_progress=True,strict=True)
    assert not y['blocking_errors']


def test_manifest_nested_and_overlap(tmp_path):
    data={'15':['h1','h2'],'30':['h1','h2','h3'],'45':['h1','h2','h3','h4']}
    paths={}
    for k,ids in data.items():
        p=tmp_path/f'{k}.json';p.write_text(json.dumps([{'repo_id':i,'split':'train'} for i in ids]));paths[k]=p
    a=_load('diagnostics/audit_task_manifests.py')
    d=a.audit(paths)
    assert all(x['strict_nested'] for x in d['nesting'])
    paths['45'].write_text(json.dumps([{'repo_id':'h4'}]))
    d=a.audit(paths)
    assert not d['nesting'][-1]['strict_nested']


def test_static_paired_contract(tmp_path):
    src=Path('/mnt/data/lerobot_paired_dataset.py')
    if not src.exists():pytest.skip('No uploaded source available in this environment')
    original=Path('/mnt/data')
    a=_load('diagnostics/audit_training_protocol.py')
    paths=dict(dataset=original/'lerobot_paired_dataset.py',agent=original/'agent.py',
               train=original/'train_hypericl_imitator(1).py',
               eval=original/'eval_hypericl_imitator(1).py',config=original/'config(1).py')
    d=a.analyze(tmp_path,paths)
    assert not d['auxiliary_supervision']['robot_next_obs']['available_end_to_end']
    assert not d['auxiliary_supervision']['robot_video']['available_end_to_end']
    assert d['source_patterns']['updates_are_length_dependent']
    assert d['source_patterns']['evaluation_default_online_feedback']


def test_expert_bank_spectrum():
    torch=pytest.importorskip('torch')
    a=_load('diagnostics/audit_expert_bank.py')
    sd={'bank.A.test':torch.randn(4,2,5),'bank.B.test':torch.randn(4,7,2)}
    d=a.spectrum(sd,top=(1,2,4))
    assert d['test']['n_experts']==4
    x=d['test']['cumulative_explained_variance']
    assert 0<=x['1']<=x['2']<=x['4']+1e-6
    assert abs(x['4']-1)<1e-5
