#!/usr/bin/env python3
"""Read-only source-contract auditor for paired HyperICL, including evaluation flags.

Does not import mani_skill, datasets or instantiate DINO/GPU models.
No conclusion about actual gradient magnitude is drawn from static checks.
"""
from __future__ import annotations
import argparse,ast,json,re
from pathlib import Path


def _methods(tree, classname):
    for n in tree.body:
        if isinstance(n,ast.ClassDef) and n.name==classname:
            return {f.name:f for f in n.body if isinstance(f,(ast.FunctionDef,ast.AsyncFunctionDef))}
    return {}


def _fn(tree,name):
    for n in tree.body:
        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name:return n
    return None


def _literal_setitems(func):
    """Strings from dict literal result keys, literal assignments and dict subscripts.
    The result is intentionally an over-approximation of possible output fields.
    """
    fields=set()
    if func is None:return fields
    for n in ast.walk(func):
        if isinstance(n,ast.Dict):
            fields.update(k.value for k in n.keys if isinstance(k,ast.Constant) and isinstance(k.value,str))
        if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name) and n.value.id in ('result','collated'):
            v=n.slice
            if isinstance(v,ast.Constant) and isinstance(v.value,str):fields.add(v.value)
    return fields


def analyze(repo:Path, paths:dict[str,Path]|None=None):
    paths=paths or {}
    source={
        'dataset':paths.get('dataset',repo/'examples/baselines/lerobot_dataset/lerobot_paired_dataset.py'),
        'agent':paths.get('agent',repo/'examples/baselines/hypericl/agent.py'),
        'train':paths.get('train',repo/'examples/baselines/hypericl/train_hypericl_imitator.py'),
        'eval':paths.get('eval',repo/'examples/baselines/hypericl/eval_hypericl_imitator.py'),
        'config':paths.get('config',repo/'examples/baselines/hypericl/config.py'),
    }
    for k,p in source.items():
        if not p.exists():raise FileNotFoundError(f'{k}: {p}')
    text={k:p.read_text(encoding='utf-8') for k,p in source.items()}
    trees={k:ast.parse(t,filename=str(source[k])) for k,t in text.items()}
    dset=_methods(trees['dataset'],'HumanSimPairedDataset')
    sample_fields=_literal_setitems(dset.get('__getitem__'))
    collate_fields=_literal_setitems(_fn(trees['dataset'],'collate_paired_batch'))
    available=sample_fields & collate_fields
    # nested robot_obs checked separately, not counted as top-level supervision.
    consumed={
      'robot_next_obs': 'batch.get("robot_next_obs")' in text['agent'] or "batch.get('robot_next_obs')" in text['agent'],
      'robot_video': '"robot_video" in batch' in text['agent'] or "'robot_video' in batch" in text['agent'],
      'robot_progress': ('robot_progress' in text['agent']),
      'robot_frame_index': ('robot_frame_index' in text['agent']),
      'robot_episode_length': ('robot_episode_length' in text['agent']),
    }
    optional={k:{'producer_getitem':k in sample_fields,'producer_collate':k in collate_fields,
                 'available_end_to_end':k in available,'consumer_present':present}
              for k,present in consumed.items()}
    train=text['train'];agent=text['agent'];cfg=text['config'];ev=text['eval']
    patterns={
        'train_drop_last_true': 'drop_last=True' in train,
        'updates_are_length_dependent': 'micro_steps_per_epoch = len(dataloader)' in train and 'steps_per_epoch = micro_steps_per_epoch // accum_steps' in train,
        'cosine_total_steps_depends_on_dataset': 'total_steps = args.total_epochs * steps_per_epoch' in train and 'CosineAnnealingLR' in train,
        'stage_A_without_task_prompt': 'Stage A uses control only; no prompt/task identity is required.' in agent,
        'cache_enabled_by_default': bool(re.search(r'dino_cache_enabled:\s*bool\s*=\s*True',cfg)),
        'init_stage_E_svd_resets_atoms': 'args.stage in ("D", "E") and args.init_dict_from_bank' in train,
        'evaluation_default_online_feedback': bool(re.search(r'--state-update-every[^\n]+default=1',ev)),
        'evaluation_default_ttt_disabled': bool(re.search(r'--ttt-steps[^\n]+default=0',ev)),
        'evaluation_default_temporal_agg_enabled': bool(re.search(r'--temporal-agg[^\n]+default=True',ev)),
        'evaluation_ignores_human_text': 'del human_desc' in agent,
        'eval_explicit_temporal_agg': 'temporal_agg=args.temporal_agg' in ev,
    }
    report={
      'source_files':{k:str(v) for k,v in source.items()},
      'paired_sample_fields':sorted(sample_fields),
      'paired_video_collate_fields':sorted(collate_fields),
      'paired_top_level_fields':sorted(available),
      'auxiliary_supervision':optional,
      'source_patterns':patterns,
      'notes':[
        'Static AST identifies possible __getitem__/collate fields, not whether fields are always non-null.',
        'Missing robot_next_obs implies world_loss is skipped in paired training path unless another wrapper injects it.',
        'Missing robot_progress/index/length means paired Stage-C robot progress supervision is unavailable.',
        'Missing robot_video disables explicit human-robot domain alignment branch.',
        'actual checkpoint args and evaluation CLI overrides can differ from dataclass defaults.',
        'equal epochs with variable len(dataset) is not equal optimizer steps even if epochs equal.'
      ]
    }
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--dataset',type=Path)
    p.add_argument('--agent',type=Path)
    p.add_argument('--train',type=Path)
    p.add_argument('--eval',type=Path)
    p.add_argument('--config',type=Path)
    p.add_argument('--out',type=Path,default=Path('runs/audits/training_protocol.json'))
    a=p.parse_args()
    alt={k:getattr(a,k) for k in ('dataset','agent','train','eval','config') if getattr(a,k) is not None}
    d=analyze(a.repo.resolve(),alt)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'auxiliary_supervision':d['auxiliary_supervision'],'source_patterns':d['source_patterns']},indent=2))
    print('Saved',a.out)
if __name__=='__main__':main()
