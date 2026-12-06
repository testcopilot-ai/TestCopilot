import csv
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path.home() / "ScenarioGenerated"

TASK_ROOT = ROOT / "Real_project_validation" / "real_project_tasks_50_repaired"
OUT_ROOT = ROOT / "Real_project_validation" / "outputs_50_repaired"
VAL_ROOT = ROOT / "Real_project_validation" / "validation_46_repaired"
RESULT_CSV = ROOT / "Real_project_validation" / "task_selection" / "validation_results_46_repaired.csv"
SHIM_ROOT = ROOT / "Real_project_validation" / "validation_shims"

VAL_ROOT.mkdir(parents=True, exist_ok=True)
SHIM_ROOT.mkdir(parents=True, exist_ok=True)

(SHIM_ROOT / "sitecustomize.py").write_text("""
import collections
import collections.abc
import inspect

for name in ["Mapping", "MutableMapping", "Sequence", "MutableSequence", "Iterable", "Iterator", "Callable"]:
    if not hasattr(collections, name) and hasattr(collections.abc, name):
        setattr(collections, name, getattr(collections.abc, name))

if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec
""", encoding="utf-8")


def run(cmd, cwd=None, timeout=1800, stdout_path=None, stderr_path=None, env=None):
    cmd = [str(x) for x in cmd]
    print("[CMD]", " ".join(cmd))
    if stdout_path and stderr_path:
        with open(stdout_path, "w", encoding="utf-8") as out, open(stderr_path, "w", encoding="utf-8") as err:
            p = subprocess.run(cmd, cwd=cwd, text=True, stdout=out, stderr=err, timeout=timeout, env=env)
    else:
        p = subprocess.run(cmd, cwd=cwd, text=True, timeout=timeout, env=env)
    return p.returncode


def make_env(repo_path):
    env = os.environ.copy()
    parts = [str(SHIM_ROOT), str(repo_path)]
    old = env.get("PYTHONPATH", "")
    if old:
        parts.append(old)
    env["PYTHONPATH"] = ":".join(parts)
    env["PYTHONNOUSERSITE"] = "1"
    env.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION", "1.0")
    env.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION_FOR_ASTROPY", "1.0")
    return env


def clean_repo(repo_path):
    run(["git", "reset", "--hard"], cwd=repo_path, timeout=600)
    run(["git", "clean", "-fdx"], cwd=repo_path, timeout=600)


def commit_exists(repo_path, commit):
    if not commit:
        return False
    rc = run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo_path, timeout=120)
    if rc == 0:
        return True
    run(["git", "fetch", "--all", "--tags", "--prune"], cwd=repo_path, timeout=1200)
    rc = run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo_path, timeout=120)
    return rc == 0


def checkout_commit(repo_path, commit):
    clean_repo(repo_path)
    return run(["git", "checkout", "-f", commit], cwd=repo_path, timeout=600) == 0


def apply_patch(repo_path, patch_path):
    for args in [
        ["git", "apply", str(patch_path)],
        ["git", "apply", "-p0", str(patch_path)],
        ["git", "apply", "-p1", str(patch_path)],
    ]:
        rc = run(args, cwd=repo_path, timeout=600)
        if rc == 0:
            return True
        run(["git", "reset", "--hard"], cwd=repo_path, timeout=600)
        run(["git", "clean", "-fdx"], cwd=repo_path, timeout=600)
    return False


def install_test(repo_path, generated_test):
    test_dir = repo_path / "tests" / "testcopilot_generated"
    test_dir.mkdir(parents=True, exist_ok=True)
    (test_dir / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(generated_test, test_dir / "test_generated.py")


def run_generated_test(repo_path, repo, stdout_path, stderr_path):
    env = make_env(repo_path)

    if repo == "django/django" and (repo_path / "tests" / "runtests.py").exists():
        return run(
            ["python", "tests/runtests.py", "testcopilot_generated", "-v", "2"],
            cwd=repo_path,
            timeout=2400,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            env=env,
        )

    return run(
        ["python", "-m", "pytest", "tests/testcopilot_generated/test_generated.py", "-q"],
        cwd=repo_path,
        timeout=2400,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        env=env,
    )


def count_tests(test_path):
    text = test_path.read_text(errors="ignore")
    return sum(1 for line in text.splitlines() if line.strip().startswith("def test_"))


rows = []

for task_dir in sorted(TASK_ROOT.iterdir()):
    if not task_dir.is_dir():
        continue

    task_name = task_dir.name
    meta_path = task_dir / "metadata.json"
    issue_path = task_dir / "issue.md"
    generated_test = OUT_ROOT / task_name / "generated_test.py"
    val_dir = VAL_ROOT / task_name
    val_dir.mkdir(parents=True, exist_ok=True)

    row = {
        "task_name": task_name,
        "instance_id": "",
        "repo": "",
        "generated_tests": "0",
        "buggy_status": "NOT_RUN",
        "fixed_status": "NOT_RUN",
        "valid_regression": "FALSE",
        "notes": "",
    }

    if not meta_path.exists() or not issue_path.exists():
        row["notes"] = "MISSING_METADATA_OR_ISSUE"
        rows.append(row)
        continue

    data = json.loads(meta_path.read_text(errors="ignore"))
    repo = data.get("repo", "")
    instance_id = data.get("instance_id") or data.get("task_id") or task_name
    base_commit = data.get("base_commit", "")
    patch = data.get("patch", "")
    repo_path = Path(data.get("repo_path", ""))

    row["instance_id"] = instance_id
    row["repo"] = repo

    if not generated_test.exists():
        row["notes"] = "NO_GENERATED_TEST"
        rows.append(row)
        continue

    row["generated_tests"] = str(count_tests(generated_test))

    if not (repo_path / ".git").exists():
        row["notes"] = "BAD_REPO_PATH"
        rows.append(row)
        continue

    if not base_commit or not patch:
        row["notes"] = "MISSING_BASE_COMMIT_OR_PATCH"
        rows.append(row)
        continue

    if not commit_exists(repo_path, base_commit):
        row["notes"] = "BAD_COMMIT"
        rows.append(row)
        continue

    patch_path = val_dir / "gold.patch"
    patch_path.write_text(patch, encoding="utf-8")

    print("\n" + "=" * 100)
    print(task_name, repo, instance_id)
    print("=" * 100)

    # Buggy run.
    if not checkout_commit(repo_path, base_commit):
        row["notes"] = "CHECKOUT_BUGGY_FAILED"
        rows.append(row)
        continue

    install_test(repo_path, generated_test)

    buggy_rc = run_generated_test(
        repo_path,
        repo,
        val_dir / "buggy_stdout.txt",
        val_dir / "buggy_stderr.txt",
    )

    row["buggy_status"] = "PASS_ON_BUGGY" if buggy_rc == 0 else "FAIL_ON_BUGGY"

    # Fixed run.
    if not checkout_commit(repo_path, base_commit):
        row["notes"] = "CHECKOUT_FIXED_BASE_FAILED"
        rows.append(row)
        continue

    if not apply_patch(repo_path, patch_path):
        row["fixed_status"] = "PATCH_APPLY_FAILED"
        row["notes"] = "PATCH_APPLY_FAILED"
        rows.append(row)
        continue

    install_test(repo_path, generated_test)

    fixed_rc = run_generated_test(
        repo_path,
        repo,
        val_dir / "fixed_stdout.txt",
        val_dir / "fixed_stderr.txt",
    )

    row["fixed_status"] = "PASS_ON_FIXED" if fixed_rc == 0 else "FAIL_ON_FIXED"

    if row["buggy_status"] == "FAIL_ON_BUGGY" and row["fixed_status"] == "PASS_ON_FIXED":
        row["valid_regression"] = "TRUE"

    rows.append(row)

    # Leave repo clean for next task.
    clean_repo(repo_path)


fields = [
    "task_name",
    "instance_id",
    "repo",
    "generated_tests",
    "buggy_status",
    "fixed_status",
    "valid_regression",
    "notes",
]

RESULT_CSV.parent.mkdir(parents=True, exist_ok=True)
with RESULT_CSV.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

print("\n[WROTE]", RESULT_CSV)
print("Rows:", len(rows))
