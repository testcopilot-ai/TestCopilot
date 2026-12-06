#!/usr/bin/env python3
"""Prepare isolated SWE-bench buggy checkouts; preserve historical inputs/results.

Default mode: read-only Git audit, writes one new CSV report.
--create: adds *separate Git worktrees* at verified SWE-bench base commits,
          writes new task metadata copies pointing to them.
Never resets, cleans, applies patches, or deletes original folders.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path


def git(cwd: Path, *args: str, timeout: int = 40) -> tuple[str, str]:
    try:
        p = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True,
                           text=True, check=False, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return "", str(exc)
    if p.returncode:
        return "", (p.stderr or p.stdout).strip()[:500]
    return p.stdout.strip(), ""


def distinct_path(path: Path) -> Path:
    if not path.exists():
        return path
    for i in range(2, 100):
        candidate = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError("Too many previous audit files; choose another report path")


def under(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def verify_checkout(path: Path, sha: str) -> tuple[bool, str]:
    head, err = git(path, "rev-parse", "HEAD")
    if err or head != sha:
        return False, f"worktree HEAD mismatch: {head or err}"
    root, err = git(path, "rev-parse", "--show-toplevel")
    if err or Path(root).resolve() != path.resolve():
        return False, "path is not the intended isolated worktree"
    porcelain, err = git(path, "status", "--porcelain", "--untracked-files=all")
    if err or porcelain:
        return False, f"worktree is not clean: {err or porcelain[:180]}"
    return True, ""


def write_stage_task(src: Path, dest: Path, metadata: dict, repo_path: Path) -> tuple[bool, str]:
    if dest.exists():
        meta_path = dest / "metadata.json"
        if not meta_path.exists():
            return False, "staging destination exists without metadata; left untouched"
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return False, f"cannot read existing staged metadata: {exc}"
        issue = src / "issue.md"
        existing_issue = dest / "issue.md"
        if (existing.get("repo_path") == str(repo_path)
            and existing.get("instance_id") == metadata.get("instance_id")
            and issue.is_file() and existing_issue.is_file()
            and hashlib.sha256(issue.read_bytes()).digest() == hashlib.sha256(existing_issue.read_bytes()).digest()):
            return True, "already staged and matched"
        return False, "staging destination exists with different data; left untouched"
    if not (src / "issue.md").is_file():
        return False, "source issue.md missing"
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copy2(src / "issue.md", dest / "issue.md")
    staged_meta = dict(metadata)
    staged_meta["repo_path"] = str(repo_path)
    (dest / "metadata.json").write_text(json.dumps(staged_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return True, "created new staging input; source unchanged"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks-root", default="Real_project_validation/real_project_tasks_50")
    ap.add_argument("--stage-root", default="Real_project_validation/checkout_ready_tasks_v2")
    ap.add_argument("--worktrees-root", default="Real_project_validation/isolated_buggy_worktrees_v2")
    ap.add_argument("--report-dir", default="Real_project_validation/checkout_setup_audit_v2")
    ap.add_argument("--create", action="store_true", help="Create worktrees/staged inputs; otherwise read-only audit")
    ap.add_argument("--max-create", type=int, default=2,
                    help="Maximum *new* worktrees this invocation (default 2 to protect disk space)")
    ap.add_argument("--min-free-gb", type=float, default=5.0,
                    help="Stop before creating a worktree if filesystem free space is below this amount")
    args = ap.parse_args()

    tasks_root = Path(args.tasks_root).expanduser().resolve()
    stage_root = Path(args.stage_root).expanduser().resolve()
    worktrees_root = Path(args.worktrees_root).expanduser().resolve()
    report_dir = Path(args.report_dir).expanduser().resolve()
    if not tasks_root.is_dir():
        ap.error(f"tasks-root missing: {tasks_root}")
    if args.max_create < 0 or args.min_free_gb < 0:
        ap.error("--max-create and --min-free-gb cannot be negative")
    if under(stage_root, tasks_root) or under(worktrees_root, tasks_root):
        ap.error("Output directories must not be inside source task directory")
    if stage_root == worktrees_root or under(worktrees_root, stage_root) or under(stage_root, worktrees_root):
        ap.error("stage and worktree roots must be separate")

    task_dirs = sorted([p for p in tasks_root.iterdir() if p.is_dir() and (p / "metadata.json").is_file()])
    records: list[dict[str, str]] = []
    new_created = 0
    for task_dir in task_dirs:
        row = {"task_folder": task_dir.name, "task_id": "", "repo": "", "base_commit": "",
               "source_repo_path": "", "source_head": "", "base_resolved": "",
               "target_worktree": "", "staged_task_dir": "", "action": "", "details": ""}
        try:
            meta = json.loads((task_dir / "metadata.json").read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("not a metadata object")
        except Exception as exc:
            row["action"], row["details"] = "BAD_METADATA", str(exc)
            records.append(row); continue

        row["task_id"] = str(meta.get("instance_id") or task_dir.name)
        row["repo"] = str(meta.get("repo") or "")
        base = str(meta.get("base_commit") or "").strip()
        row["base_commit"] = base
        repo_s = str(meta.get("repo_path") or "").strip()
        row["source_repo_path"] = repo_s
        if not base:
            row["action"] = "MISSING_BASE_COMMIT_NOT_RUNNABLE"
            records.append(row); continue
        if not repo_s or not Path(repo_s).expanduser().is_dir():
            row["action"] = "MISSING_SOURCE_REPO"
            records.append(row); continue
        repo_path = Path(repo_s).expanduser().resolve()
        root_s, err = git(repo_path, "rev-parse", "--show-toplevel")
        if err:
            row["action"], row["details"] = "BAD_GIT_REPO", err
            records.append(row); continue
        git_root = Path(root_s).resolve()
        if under(stage_root, git_root) or under(worktrees_root, git_root):
            # This is a Git tree check: the worktrees must not be created inside
            # a repository being audited to avoid dirtying the source checkout.
            row["action"], row["details"] = "OUTPUT_INSIDE_SOURCE_REPOSITORY", str(git_root)
            records.append(row); continue
        resolved, err = git(repo_path, "rev-parse", "--verify", base + "^{commit}")
        if err or not re.fullmatch(r"[0-9a-fA-F]{40,64}", resolved):
            row["action"], row["details"] = "BASE_COMMIT_NOT_AVAILABLE", err
            records.append(row); continue
        row["base_resolved"] = resolved
        head, err = git(repo_path, "rev-parse", "HEAD")
        if err:
            row["action"], row["details"] = "HEAD_UNKNOWN", err
            records.append(row); continue
        row["source_head"] = head
        target_worktree = worktrees_root / task_dir.name
        staged_task = stage_root / task_dir.name
        row["target_worktree"] = str(target_worktree)
        row["staged_task_dir"] = str(staged_task)

        if head == resolved:
            porcelain, err = git(repo_path, "status", "--porcelain", "--untracked-files=all")
            if err or porcelain:
                row["action"], row["details"] = "SOURCE_CHECKOUT_DIRTY", err or porcelain[:200]
                records.append(row); continue
            checked_repo = repo_path
            row["action"] = "SOURCE_ALREADY_AT_BASE"
        else:
            checked_repo = target_worktree
            if target_worktree.exists():
                good, details = verify_checkout(target_worktree, resolved)
                if not good:
                    row["action"], row["details"] = "EXISTING_WORKTREE_NOT_VERIFIED", details
                    records.append(row); continue
                row["action"] = "EXISTING_WORKTREE_VERIFIED"
            elif not args.create:
                row["action"] = "NEEDS_ISOLATED_WORKTREE"
                records.append(row); continue
            elif new_created >= args.max_create:
                row["action"] = "LIMIT_REACHED_DEFERRED"
                records.append(row); continue
            else:
                probe_dir = worktrees_root if worktrees_root.exists() else worktrees_root.parent
                while not probe_dir.exists():
                    probe_dir = probe_dir.parent
                free_gb = shutil.disk_usage(probe_dir).free / 1024**3
                if free_gb < args.min_free_gb:
                    row["action"] = "DISK_SPACE_GUARD"
                    row["details"] = f"{free_gb:.2f} GiB free; requires at least {args.min_free_gb:.2f} GiB"
                    records.append(row); continue
                worktrees_root.mkdir(parents=True, exist_ok=True)
                # Worktree creation reuses the existing Git object database;
                # it does not reset or edit files in the shared checkout.
                _stdout, err = git(git_root, "worktree", "add", "--detach", str(target_worktree), resolved, timeout=600)
                if err:
                    row["action"], row["details"] = "WORKTREE_CREATION_FAILED", err
                    records.append(row); continue
                good, details = verify_checkout(target_worktree, resolved)
                if not good:
                    row["action"], row["details"] = "NEW_WORKTREE_NOT_VERIFIED", details
                    records.append(row); continue
                new_created += 1
                row["action"] = "CREATED_WORKTREE"
        if args.create:
            ok, details = write_stage_task(task_dir, staged_task, meta, checked_repo)
            if not ok:
                row["action"] = "STAGE_FAILED_" + row["action"]
            row["details"] = details
        records.append(row)

    report_dir.mkdir(parents=True, exist_ok=True)
    prefix = "created" if args.create else "dryrun"
    report = distinct_path(report_dir / f"checkout_preparation_{prefix}.csv")
    with report.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]) if records else [])
        w.writeheader(); w.writerows(records)
    print("Source task folders:", len(task_dirs))
    print("Worktrees newly created:", new_created)
    print("Staged task inputs present:", len(list(stage_root.glob("*/metadata.json"))) if stage_root.exists() else 0)
    print("STATUS SUMMARY:")
    for status, n in Counter(r["action"] for r in records).most_common():
        print(f"  {status}: {n}")
    print("Audit:", report)
    print("Original task directories and shared checkout files were not deleted, reset, or overwritten.")
    if not args.create:
        print("Dry run only. No worktrees or staged task inputs were created.")
    else:
        print("New worktrees use disk space; monitor `df -h` before further --create calls.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
