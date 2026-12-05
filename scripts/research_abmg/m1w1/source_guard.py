"""Fail-closed verifier for the exact prior-paper source pins."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


def verify(repo_root: Path, pin_file: Path) -> dict[str, Any]:
    pins = json.loads(pin_file.read_text(encoding="utf-8"))
    commit = str(pins["commit"])
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root,
                          check=True, capture_output=True, text=True).stdout.strip()
    result = {"expected_head": commit, "actual_head": head, "head_matches": head == commit,
              "files": [], "status": "PASS"}
    if head != commit:
        result["status"] = "BLOCKED"
    for entry in pins["files"]:
        rel = str(entry["path"])
        source = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=repo_root,
                                capture_output=True)
        if source.returncode != 0:
            result["files"].append({"path": rel, "status": "MISSING_PINNED_OBJECT"})
            result["status"] = "BLOCKED"
            continue
        source_sha = hashlib.sha256(source.stdout).hexdigest()
        work_path = repo_root / Path(rel)
        work_sha = hashlib.sha256(work_path.read_bytes()).hexdigest() if work_path.is_file() else None
        source_matches = source_sha == entry["source_sha256"]
        worktree_matches = work_sha == entry["source_sha256"]
        row = {"path": rel, "source_sha256": source_sha,
               "expected_sha256": entry["source_sha256"],
               "pinned_object_matches": source_matches,
               "worktree_sha256": work_sha,
               "worktree_matches_pin": worktree_matches,
               "status": "PASS" if source_matches and worktree_matches else "BLOCKED"}
        result["files"].append(row)
        if row["status"] != "PASS":
            result["status"] = "BLOCKED"
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior-repo", type=Path, required=True)
    parser.add_argument("--pins", type=Path,
                        default=Path(__file__).with_name("source_pins.json"))
    args = parser.parse_args()
    result = verify(args.prior_repo.resolve(), args.pins.resolve())
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
