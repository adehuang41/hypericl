#!/usr/bin/env python3
"""Audit exact vs fuzzy human-task pairing WITHOUT constructing LeRobot datasets.

The historical paired loader permits `h_id in repo_id`, which aliases H4 to H40.
This tool only analyzes JSON metadata. It never edits the repository.
"""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path


def _rows(path: Path, split: str):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected list of config entries")
    return [e for e in data if e.get("split", "train") == split]


def _rid(entry):
    return str(entry.get("repo_id", entry.get("task_id", "")))


def _exact(repo_id: str, task_id: str) -> bool:
    """Match complete final path segment, not a substring (human_H4 != human_H40)."""
    return repo_id.rstrip("/").split("/")[-1] == task_id


def _historical(repo_id: str, task_id: str) -> bool:
    return repo_id == task_id or repo_id.endswith(task_id) or task_id in repo_id


def audit(mapping: dict, human_rows: list, sim_rows: list) -> dict:
    mappings = mapping["task_mappings"]
    ids = sorted({str(m["human_task_id"]) for m in mappings})
    h = [_rid(e) for e in human_rows]
    s = [_rid(e) for e in sim_rows]
    lookup = {}
    problems = []
    for task_id in ids:
        exact = [r for r in h if _exact(r, task_id)]
        fuzzy = [r for r in h if _historical(r, task_id)]
        selected = fuzzy[0] if fuzzy else None
        entry = {"human_task_id": task_id, "exact_matches": exact,
                 "historical_candidates": fuzzy, "historical_selected": selected,
                 "correct_selected": selected is not None and _exact(selected, task_id),
                 "has_exact": bool(exact),
                 "ambiguous_historical": len(set(fuzzy)) > 1}
        if selected is not None and not entry["correct_selected"]:
            problems.append({"type": "wrong_human_identity", **entry})
        if not exact and fuzzy:
            problems.append({"type": "false_valid_human_task", **entry})
        if len(exact) > 1:
            problems.append({"type": "duplicate_exact_human_repos", **entry})
        lookup[task_id] = entry
    sim_to_human = {}
    for m in mappings:
        for sid in m.get("sim_task_id", []):
            sim_to_human[str(sid)] = str(m["human_task_id"])
    incorrect_sim_repos = []
    all_sim_repos = []
    for sid in s:
        task = sim_to_human.get(sid)
        if not task:
            continue
        all_sim_repos.append(sid)
        rec = lookup[task]
        if rec["historical_selected"] and not rec["correct_selected"]:
            incorrect_sim_repos.append({"sim_repo_id": sid, "human_task_id": task,
                                        "selected_wrong_repo": rec["historical_selected"],
                                        "has_exact": rec["has_exact"]})
    return {"num_human_config_repos": len(h), "num_sim_config_repos": len(s),
            "mapped_sim_repos": len(all_sim_repos),
            "potential_wrong_identity_sim_repos": incorrect_sim_repos,
            "summary": {"wrong_human_identity_tasks": sum(not r["correct_selected"] and r["historical_selected"] is not None for r in lookup.values()),
                        "false_valid_human_tasks": sum(not r["has_exact"] and r["historical_selected"] is not None for r in lookup.values()),
                        "affected_sim_repos": len(incorrect_sim_repos)},
            "issues": problems, "human_task_details": lookup,
            "caveats": ["Static manifest audit; does not verify episode existence or actual Stage C/D runtime membership.",
                         "Does not inspect task registry in old checkpoints; Stage B aliasing requires checkpoint evidence."]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--human", type=Path, required=True)
    p.add_argument("--sim", type=Path, required=True)
    p.add_argument("--task-mapping", type=Path, required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--out", type=Path, default=Path("runs/audits/pairing_identity.json"))
    p.add_argument("--strict", action="store_true", help="Return exit code 2 if any wrong identity found")
    a = p.parse_args()
    d = audit(json.loads(a.task_mapping.read_text()), _rows(a.human, a.split), _rows(a.sim, a.split))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved", a.out)
    print(json.dumps(d["summary"], indent=2))
    for issue in d["issues"]:
        if issue["type"] == "wrong_human_identity":
            print("[WRONG]", issue["human_task_id"], "=>", issue["historical_selected"],
                  "exact:", issue["exact_matches"])
    if a.strict and d["summary"]["wrong_human_identity_tasks"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
