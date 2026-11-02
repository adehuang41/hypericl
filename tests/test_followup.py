from pathlib import Path
import importlib.util
import pytest

HERE=Path(__file__).resolve().parents[1]/'diagnostics'

def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE/f'{name}.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

def test_h4_collision():
    audit=load('audit_pairing_identity').audit
    mapping={'task_mappings':[{'human_task_id':'human_H4','sim_task_id':['L0_X']},
                              {'human_task_id':'human_H40','sim_task_id':['L0_Y']}]}
    human=[{'repo_id':'human_H40'}]
    sim=[{'repo_id':'L0_X'},{'repo_id':'L0_Y'}]
    d=audit(mapping,human,sim)
    assert d['summary']['wrong_human_identity_tasks']==1
    assert d['summary']['affected_sim_repos']==1
    assert d['human_task_details']['human_H4']['historical_selected']=='human_H40'

def test_exact_human_names_are_safe():
    audit=load('audit_pairing_identity').audit
    mapping={'task_mappings':[{'human_task_id':'human_H4','sim_task_id':['L0_X']},
                              {'human_task_id':'human_H40','sim_task_id':['L0_Y']}]}
    d=audit(mapping,[{'repo_id':'human_H40'},{'repo_id':'human_H4'}],
            [{'repo_id':'L0_X'},{'repo_id':'L0_Y'}])
    # H40 is first: original code still picks H40 for H4, even with a valid H4!
    assert d['summary']['wrong_human_identity_tasks']==1
    assert d['human_task_details']['human_H4']['has_exact']

def test_atom_projection_exact_small():
    torch=pytest.importorskip('torch')
    p=load('compare_expert_banks')
    A=torch.tensor([[[1.,0.]],[[0.,1.]]]); B=torch.ones(2,2,1)
    P=torch.tensor([[[1.,1.]]]);Q=torch.tensor([[[1.],[0.]]])
    r=p._project_ratio(A,B,P,Q)
    assert r==pytest.approx(0.5,abs=1e-6)

def test_spectrum_median():
    torch=pytest.importorskip('torch')
    p=load('compare_expert_banks')
    sd={'bank.A.b1__q':torch.randn(3,2,4), 'bank.B.b1__q':torch.randn(3,5,2)}
    rows=p.analyze_bank(sd,[1,2,3])
    assert len(rows)==1
    assert 0<=rows[0]['ideal_top1']<=rows[0]['ideal_top3']+1e-6
    assert rows[0]['ideal_top3']==pytest.approx(1,abs=1e-6)
