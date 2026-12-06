import csv
import json
import shutil
import subprocess
import os
from pathlib import Path

ROOT = Path.home() / "ScenarioGenerated"
TASK_ROOT = ROOT / "Real_project_validation" / "real_project_tasks_50"
OUT_ROOT = ROOT / "Real_project_validation" / "outputs_50"
VAL_ROOT = ROOT / "Real_project_validation" / "validation_50"
RESULT_CSV = ROOT / "Real_project_validation" / "task_selection" / "validation_results_50.csv"

VAL_ROOT.mkdir(parents=True, exist_ok=True)

def make_env(repo_path=None):
    env = os.environ.copy()
    shim_path = str(ROOT / "Real_project_validation" / "validation_shims")
    parts = [shim_path]

    if repo_path:
        parts.append(str(repo_path))

    old_pp = env.get("PYTHONPATH", "")
    if old_pp:
        parts.append(old_pp)

    env["PYTHONPATH"] = ":".join(parts)
    env["PYTHONNOUSERSITE"] = "1"
    env.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION", "1.0")
    env.setdefault("SETUPTOOLS_SCM_PRETEND_VERSION_FOR_ASTROPY", "1.0")
    return env

def run(cmd, cwd=None, timeout=1200, stdout_path=None, stderr_path=None, env=None):
    print("[CMD]", " ".join(map(str, cmd)))
    if stdout_path and stderr_path:
        with open(stdout_path, "w", encoding="utf-8") as out, open(stderr_path, "w", encoding="utf-8") as err:
            p = subprocess.run(
                list(map(str, cmd)),
                cwd=cwd,
                text=True,
                stdout=out,
                stderr=err,
                timeout=timeout,
                env=env,
            )
    else:
        p = subprocess.run(
            list(map(str, cmd)),
            cwd=cwd,
            text=True,
            timeout=timeout,
            env=env,
        )
    return p.returncode

def reset_to_commit(repo_path, commit):
    run(["git", "reset", "--hard"], cwd=repo_path)
    run(["git", "clean", "-fdx"], cwd=repo_path)

    # Make sure old SWE-bench commit is available.
    p = subprocess.run(
        ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
        cwd=repo_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if p.returncode != 0:
        run(["git", "fetch", "--all", "--tags", "--unshallow"], cwd=repo_path, timeout=1800)
        p = subprocess.run(
            ["git", "cat-file", "-e", f"{commit}^{{commit}}"],
            cwd=repo_path,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    if p.returncode != 0:
        run(["git", "fetch", "origin", commit], cwd=repo_path, timeout=1800)

    run(["git", "checkout", "-f", commit], cwd=repo_path)
    run(["git", "reset", "--hard"], cwd=repo_path)
    run(["git", "clean", "-fdx"], cwd=repo_path)

def copy_test(repo_path, generated_test):
    test_dir = repo_path / "tests" / "testcopilot_generated"
    test_dir.mkdir(parents=True, exist_ok=True)
    (test_dir / "__init__.py").write_text("", encoding="utf-8")
    target = test_dir / "test_generated.py"
    shutil.copy2(generated_test, target)
    return target

def run_generated_test(repo_path, repo, stdout_path, stderr_path):
    env = make_env(repo_path)

    if repo == "django/django" and (repo_path / "tests" / "runtests.py").exists():
        return run(
            ["python", "tests/runtests.py", "testcopilot_generated", "-v", "2"],
            cwd=repo_path,
            timeout=1800,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            env=env,
        )

    return run(
        ["python", "-m", "pytest", "tests/testcopilot_generated/test_generated.py", "-q"],
        cwd=repo_path,
        timeout=1800,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        env=env,
    )

rows = []

for task_dir in sorted([p for p in TASK_ROOT.iterdir() if p.is_dir()]):
    task_name = task_dir.name
    out_dir = OUT_ROOT / task_name
    val_dir = VAL_ROOT / task_name
    val_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((task_dir / "metadata.json").read_text())

    instance_id = meta.get("instance_id", "")
    repo = meta.get("repo", "")
    repo_path = Path(meta.get("repo_path", ""))
    base_commit = meta.get("base_commit", "")
    patch_text = meta.get("patch", "")
    generated_test = out_dir / "generated_test.py"

    result = {
        "task_name": task_name,
        "instance_id": instance_id,
        "repo": repo,
        "generated_tests": 0,
        "buggy_status": "NOT_RUN",
        "fixed_status": "NOT_RUN",
        "valid_regression": "FALSE",
        "notes": "",
    }

    print("\n" + "=" * 100)
    print(task_name)
    print("=" * 100)

    if not generated_test.exists():
        result["notes"] = "NO_GENERATED_TEST"
        rows.append(result)
        continue

    text = generated_test.read_text(errors="ignore")
    result["generated_tests"] = text.count("def test_")

    try:
        compile(text, str(generated_test), "exec")
    except Exception as e:
        result["notes"] = f"SYNTAX_ERROR: {e}"
        rows.append(result)
        continue

    if not repo_path.exists():
        result["notes"] = "NO_REPO_PATH"
        rows.append(result)
        continue

    if not base_commit:
        result["notes"] = "NO_BASE_COMMIT"
        rows.append(result)
        continue

    if not patch_text:
        result["notes"] = "NO_PATCH"
        rows.append(result)
        continue

    try:
        # 1. Buggy version.
        reset_to_commit(repo_path, base_commit)
        copy_test(repo_path, generated_test)

        buggy_rc = run_generated_test(
            repo_path,
            repo,
            val_dir / "buggy_stdout.txt",
            val_dir / "buggy_stderr.txt",
        )

        result["buggy_status"] = "FAIL_ON_BUGGY" if buggy_rc != 0 else "PASS_ON_BUGGY"

        # 2. Fixed version.
        reset_to_commit(repo_path, base_commit)

        patch_file = val_dir / "gold.patch"
        patch_file.write_text(patch_text, encoding="utf-8")

        patch_rc = run(["git", "apply", str(patch_file)], cwd=repo_path, timeout=900)

        if patch_rc != 0:
            result["fixed_status"] = "PATCH_APPLY_FAIL"
            result["notes"] = "official patch failed to apply"
            rows.append(result)
            continue

        copy_test(repo_path, generated_test)

        fixed_rc = run_generated_test(
            repo_path,
            repo,
            val_dir / "fixed_stdout.txt",
            val_dir / "fixed_stderr.txt",
        )

        result["fixed_status"] = "PASS_ON_FIXED" if fixed_rc == 0 else "FAIL_ON_FIXED"

        if result["buggy_status"] == "FAIL_ON_BUGGY" and result["fixed_status"] == "PASS_ON_FIXED":
            result["valid_regression"] = "TRUE"

    except subprocess.TimeoutExpired:
        result["notes"] = "TIMEOUT"

    except Exception as e:
        result["notes"] = f"ERROR: {e}"

    rows.append(result)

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

with RESULT_CSV.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("[WROTE]", RESULT_CSV)
