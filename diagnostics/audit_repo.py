#!/usr/bin/env python3
"""Non-destructive inventory and import/entrypoint audit for HyperICL.
Run: python diagnostics/audit_repo.py --repo /path/to/The-Imitator-Game --out /tmp/hypericl_audit
"""
from __future__ import annotations
import argparse
import ast
import collections
import hashlib
import json
from pathlib import Path
import re

SKIP = {"__pycache__", ".git", ".pytest_cache", "runs", "results", "wandb", "data", "checkpoints"}
KNOWN = ("agent.py", "config.py", "expert_bank.py", "train_hypericl_imitator.py",
         "train_hypericl_self_prompt.py", "eval_hypericl_imitator.py")


def files_under(base):
    return sorted(p for p in base.rglob("*") if p.is_file() and not any(x in SKIP for x in p.relative_to(base).parts)
                  and p.suffix != ".pyc")


def imports(path):
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, UnicodeError):
        return [], [f"syntax-error: {path}"]
    result = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            result.extend(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            result.append("." * n.level + (n.module or ""))
    return result, []


def analyze(repo):
    base = repo / "examples/baselines/hypericl"
    if not base.is_dir():
        raise SystemExit(f"Missing {base}. Pass --repo=<git root>, not hypericl directory")
    all_files = files_under(base)
    py = [p for p in all_files if p.suffix == ".py"]
    shells = [p for p in all_files if p.suffix == ".sh"]
    deps, errs, refs = {}, [], collections.defaultdict(set)
    for p in py:
        rel = p.relative_to(base).as_posix()
        names, issues = imports(p)
        deps[rel] = names
        errs.extend(issues)
        for name in names:
            if name.startswith("examples.baselines.hypericl."):
                refs[name.removeprefix("examples.baselines.hypericl.")].add(rel)
            elif name.startswith("."):
                refs[name].add(rel)
    for p in all_files:
        if p.suffix not in (".py", ".sh", ".md"):
            continue
        body = p.read_text(encoding="utf-8", errors="replace")
        for entry in KNOWN:
            module = entry.removesuffix(".py")
            if "examples.baselines.hypericl." + module in body:
                refs[module].add(p.relative_to(base).as_posix())
    digests = collections.defaultdict(list)
    for p in py:
        if p.name != "__init__.py" and p.stat().st_size > 0:
            digests[hashlib.sha256(p.read_bytes()).hexdigest()].append(str(p.relative_to(base)))
    duplicates = [v for v in digests.values() if len(v) >= 2]
    config_refs = []
    for p in shells:
        text = p.read_text(encoding="utf-8", errors="replace")
        for match in re.findall(r"(?:examples/baselines/lerobot_dataset/[^\s\"']+\.json)", text):
            config_refs.append({"source": str(p.relative_to(base)), "path": match,
                                "exists": (repo / match).exists()})
    source = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in py}
    hyper = source.get("hyper_compiler.py", "") or (base / "modules/hyper_compiler.py").read_text(encoding="utf-8") if (base / "modules/hyper_compiler.py").exists() else ""
    train = source.get("train_hypericl_imitator.py", "")
    agent = source.get("agent.py", "")
    video = (base / "modules/video_program_encoder.py").read_text(encoding="utf-8") if (base / "modules/video_program_encoder.py").exists() else ""
    flags = {
        "dead_residual_initialization": ("nn.init.zeros_(rh.weight); nn.init.zeros_(rh.bias)" in hyper and "nn.init.normal_(rh.weight[:n_a]" not in hyper),
        "stage_d_and_e_svd_init_pattern": 'args.stage in ("D", "E") and args.init_dict_from_bank' in train,
        "future_prediction_from_bidirectional_temporal_features": "self.temporal(pooled.reshape(" in video and "src, tgt = frame_g[:, :-delta]" in video,
        "world_supervision_optional": 'batch.get("robot_next_obs")' in agent,
        "robot_video_supervision_optional": 'if "robot_video" in batch:' in agent,
        "task_text_ignored_at_eval": 'del human_desc' in agent,
    }
    return dict(repo=str(repo), directory=str(base), counts={"files": len(all_files), "python": len(py), "shell": len(shells)},
                python_files=[str(p.relative_to(base)) for p in py], dependencies=deps,
                references={k: sorted(v) for k, v in refs.items()}, exact_duplicate_py=duplicates,
                config_refs=config_refs, patterns_to_review=flags, errors=errs,
                warnings=["Import references are static heuristics; never delete a file solely because it has no incoming import.",
                          "Possible patterns are not runtime proof; inspect actual code/config/loader."])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("hypericl_audit"))
    args = ap.parse_args()
    report = analyze(args.repo.resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# HyperICL repository audit", "", f"Source: `{report['directory']}`", "",
             f"Python files: {report['counts']['python']}; shell files: {report['counts']['shell']}", "",
             "## Patterns requiring verification", ""]
    lines += [f"- {'[!]' if v else '[ ]'} `{k}` = {v}" for k, v in report["patterns_to_review"].items()]
    lines += ["", "## Referenced configs in shell scripts", ""]
    lines += [f"- {'OK' if r['exists'] else 'MISSING'} `{r['path']}` (from `{r['source']}`)" for r in report['config_refs']]
    lines += ["", "## Exact duplicate Python files", ""]
    lines += ["- " + ", ".join(x) for x in report["exact_duplicate_py"]] or ["- None found"]
    lines += ["", "## Note", "", "Static checks cannot establish that unused-looking launchers or modules are safe to delete."]
    (args.out / "audit.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("Wrote", args.out / "audit.json", "and", args.out / "audit.md")
    print(json.dumps(report['patterns_to_review'], indent=2))

if __name__ == "__main__": main()
