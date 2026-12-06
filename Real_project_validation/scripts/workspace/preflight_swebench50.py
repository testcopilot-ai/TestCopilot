#!/usr/bin/env python3
"""Read-only preflight for the original SWE-bench 50-task cohort.

Checks metadata, issue files, repository location, Git HEAD/base commit,
and working-tree cleanliness without executing any tests or calling an LLM.
Writes a new audit CSV only when --output is supplied.
"""
import argparse
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path


def git(repo, *args):
    try:
        p = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True, text=True, timeout=30, check=False,
        )
        if p.returncode:
            return "", (p.stderr or p.stdout).strip()[:200]
        return p.stdout.strip(), ""
    except (OSError, subprocess.TimeoutExpired) as exc:
        return "", str(exc)[:200]


def check(folder):
    row = {
        "folder": folder.name, "task_id": "", "repo": "", "metadata_ok": "no",
        "issue_ok": "no", "base_commit_present": "no", "patch_present": "no",
        "test_patch_present": "no", "validation_metadata_complete": "no", "repo_path": "", "repo_exists": "no",
        "git_checkout": "no", "git_head": "", "commit_matches": "no",
        "working_tree_clean": "unknown", "status": "", "details": "",
    }
    issue = folder / "issue.md"
    row["issue_ok"] = "yes" if issue.is_file() and issue.stat().st_size else "no"
    meta = folder / "metadata.json"
    if not meta.is_file():
        row["status"] = "MISSING_METADATA"
        return row
    try:
        m = json.loads(meta.read_text(encoding="utf-8"))
        if not isinstance(m, dict):
            raise ValueError("metadata is not a JSON object")
    except (ValueError, OSError) as exc:
        row["status"] = "INVALID_METADATA"
        row["details"] = str(exc)[:200]
        return row
    row["metadata_ok"] = "yes"
    row["task_id"] = str(m.get("instance_id") or m.get("task_id") or "")
    row["repo"] = str(m.get("repo") or "")
    base = str(m.get("base_commit") or "").strip()
    row["base_commit_present"] = "yes" if base else "no"
    row["patch_present"] = "yes" if bool(m.get("patch")) else "no"
    row["test_patch_present"] = "yes" if bool(m.get("test_patch")) else "no"
    row["validation_metadata_complete"] = ("yes" if base and m.get("patch") and m.get("test_patch") else "no")
    repo_s = str(m.get("repo_path") or "").strip()
    row["repo_path"] = repo_s

    if row["issue_ok"] == "no":
        row["status"] = "MISSING_ISSUE"
        return row
    if not base:
        row["status"] = "MISSING_BASE_COMMIT"
        return row
    if not repo_s:
        row["status"] = "MISSING_REPO_PATH"
        return row
    repo = Path(repo_s).expanduser()
    if not repo.is_dir():
        row["status"] = "REPO_PATH_NOT_FOUND"
        return row
    row["repo_exists"] = "yes"
    root, err = git(repo, "rev-parse", "--show-toplevel")
    if err or not root:
        row["status"] = "NOT_A_GIT_CHECKOUT"
        row["details"] = err
        return row
    row["git_checkout"] = "yes"
    head, err = git(repo, "rev-parse", "HEAD")
    if err or not head:
        row["status"] = "GIT_HEAD_UNAVAILABLE"
        row["details"] = err
        return row
    row["git_head"] = head
    expected, err = git(repo, "rev-parse", "--verify", base + "^{commit}")
    if err or not expected:
        row["status"] = "BASE_COMMIT_NOT_IN_CHECKOUT"
        row["details"] = err
        return row
    row["commit_matches"] = "yes" if head == expected else "no"
    if head != expected:
        row["status"] = "WRONG_HEAD_COMMIT"
        return row
    status, err = git(repo, "status", "--porcelain", "--untracked-files=all")
    if err:
        row["status"] = "GIT_STATUS_ERROR"
        row["details"] = err
        return row
    row["working_tree_clean"] = "no" if status else "yes"
    if status:
        row["status"] = "DIRTY_CHECKOUT"
        row["details"] = "; ".join(status.splitlines()[:3])[:200]
        return row
    row["status"] = "READY_TO_GENERATE"
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks-root", required=True)
    ap.add_argument("--output", help="Optional output CSV path (new file only)")
    args = ap.parse_args()
    root = Path(args.tasks_root).expanduser().resolve()
    if not root.is_dir():
        ap.error("--tasks-root is not a directory")
    dirs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "metadata.json").exists())
    rows = [check(folder) for folder in dirs]
    print(f"Task folders with metadata: {len(rows)}")
    ids = [r["task_id"] for r in rows if r["task_id"]]
    print(f"Unique task IDs: {len(set(ids))}")
    if len(rows) != 50:
        print("WARNING: This directory does not contain exactly 50 task folders.")
    print("\nSTATUS SUMMARY (no LLM calls or test execution):")
    for status, n in sorted(Counter(r["status"] for r in rows).items()):
        print(f"  {status}: {n}")
    print("Validation metadata complete:", sum(r["validation_metadata_complete"] == "yes" for r in rows), "/", len(rows))
    print("\nTASKS NEEDING ATTENTION:")
    for r in rows:
        if r["status"] != "READY_TO_GENERATE":
            print(f"  {r['task_id'] or r['folder']}: {r['status']}")
    if args.output:
        path = Path(args.output).expanduser().resolve()
        if path.exists():
            ap.error(f"Refusing to overwrite existing audit: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
            writer.writeheader()
            writer.writerows(rows)
        print("\nAUDIT WRITTEN:", path)
    else:
        print("\nNo files written.")


if __name__ == "__main__":
    main()
