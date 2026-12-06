#!/usr/bin/env python3

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def run(cmd, cwd=None, timeout=900):
    print("[CMD]", " ".join(str(x) for x in cmd))
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )


def write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text or "", encoding="utf-8", errors="ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--validation-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()

    task_dir = Path(args.task_dir).expanduser()
    validation_dir = Path(args.validation_dir).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((task_dir / "metadata.json").read_text())
    task_id = meta["task_id"]
    repo_path = Path(meta["repo_path"]).expanduser()
    env_name = meta["env_name"]
    pr_number = meta["pr_number"]
    test_file = validation_dir / "fixed_test_final.py"

    fixed_repo = out_dir / "fixed_repo"

    print("[INFO] task_id:", task_id)
    print("[INFO] buggy repo:", repo_path)
    print("[INFO] fixed repo:", fixed_repo)
    print("[INFO] env:", env_name)
    print("[INFO] PR:", pr_number)
    print("[INFO] test:", test_file)

    if fixed_repo.exists():
        shutil.rmtree(fixed_repo)

    shutil.copytree(
        repo_path,
        fixed_repo,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
    )

    # Clean copied buggy repo.
    run(["git", "reset", "--hard"], cwd=fixed_repo, timeout=args.timeout)
    run(["git", "clean", "-fdx"], cwd=fixed_repo, timeout=args.timeout)

    branch = f"pr_{pr_number}"

    # Ensure PR branch exists, then checkout fixed version.
    p_branch = run(["git", "branch", "--list", branch], cwd=fixed_repo, timeout=args.timeout)
    if branch not in p_branch.stdout:
        p_fetch = run(["git", "fetch", "origin", f"pull/{pr_number}/head:{branch}"], cwd=fixed_repo, timeout=args.timeout)
        write(out_dir / "fetch_stdout.txt", p_fetch.stdout)
        write(out_dir / "fetch_stderr.txt", p_fetch.stderr)
        if p_fetch.returncode != 0:
            summary = {
                "task_id": task_id,
                "status": "FETCH_PR_FAILED",
                "stderr": str(out_dir / "fetch_stderr.txt")
            }
            write(out_dir / "fixed_summary.json", json.dumps(summary, indent=2))
            print(json.dumps(summary, indent=2))
            raise SystemExit(1)

    p_checkout = run(["git", "checkout", "-f", branch], cwd=fixed_repo, timeout=args.timeout)
    write(out_dir / "checkout_stdout.txt", p_checkout.stdout)
    write(out_dir / "checkout_stderr.txt", p_checkout.stderr)

    if p_checkout.returncode != 0:
        summary = {
            "task_id": task_id,
            "status": "CHECKOUT_FIXED_FAILED",
            "stderr": str(out_dir / "checkout_stderr.txt")
        }
        write(out_dir / "fixed_summary.json", json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        raise SystemExit(1)

    p_install = run(
        ["conda", "run", "-n", env_name, "python", "-m", "pip", "install", "-e", str(fixed_repo)],
        cwd=fixed_repo,
        timeout=args.timeout,
    )
    write(out_dir / "install_stdout.txt", p_install.stdout)
    write(out_dir / "install_stderr.txt", p_install.stderr)

    if p_install.returncode != 0:
        summary = {
            "task_id": task_id,
            "status": "INSTALL_FAILED",
            "stdout": str(out_dir / "install_stdout.txt"),
            "stderr": str(out_dir / "install_stderr.txt")
        }
        write(out_dir / "fixed_summary.json", json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        raise SystemExit(1)

    test_dir = fixed_repo / "tests" / "testcopilot_generated"
    test_dir.mkdir(parents=True, exist_ok=True)
    (test_dir / "__init__.py").write_text("", encoding="utf-8")

    target_test = test_dir / f"test_generated_{task_id}.py"
    shutil.copyfile(test_file, target_test)

    p_test = run(
        ["conda", "run", "-n", env_name, "python", "tests/runtests.py", "testcopilot_generated", "-v", "2"],
        cwd=fixed_repo,
        timeout=args.timeout,
    )
    write(out_dir / "fixed_stdout.txt", p_test.stdout)
    write(out_dir / "fixed_stderr.txt", p_test.stderr)

    status = "PASS_ON_FIXED" if p_test.returncode == 0 else "FAIL_ON_FIXED"

    summary = {
        "task_id": task_id,
        "status": status,
        "returncode": p_test.returncode,
        "fixed_repo": str(fixed_repo),
        "generated_test": str(target_test),
        "stdout": str(out_dir / "fixed_stdout.txt"),
        "stderr": str(out_dir / "fixed_stderr.txt")
    }

    write(out_dir / "fixed_summary.json", json.dumps(summary, indent=2))
    print("\nDONE")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
