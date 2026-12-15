import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path.home() / "ScenarioGenerated"
ACR_ROOT = ROOT / "auto-code-rover"

META = ACR_ROOT / "custom_acr_tasks/real_project_50_same191_acr_metadata.jsonl"
TEST_ROOT = ACR_ROOT / "generated_tests_real_project_50_acr/real_project_50_same191"
OUT_ROOT = ACR_ROOT / "acr_real_project_50_validation_output"

OUT_ROOT.mkdir(parents=True, exist_ok=True)

def run(cmd, cwd=None, timeout=300):
    print("[CMD]", " ".join(str(x) for x in cmd))
    try:
        p = subprocess.run(
            cmd,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as e:
        return 124, (e.stdout or "") + "\n[TIMEOUT]\n"

def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(text), encoding="utf-8", errors="ignore")

def apply_patch(repo_dir, patch_text):
    patch_file = repo_dir / "__developer_patch.diff"
    patch_file.write_text(patch_text, encoding="utf-8", errors="ignore")

    rc, out = run(["git", "apply", str(patch_file)], cwd=repo_dir)
    if rc != 0:
        rc2, out2 = run(["git", "apply", "--reject", "--whitespace=fix", str(patch_file)], cwd=repo_dir)
        return rc2, out + "\n\n--- RETRY ---\n" + out2
    return rc, out

items = []
for line in META.read_text(encoding="utf-8").splitlines():
    if line.strip():
        items.append(json.loads(line))

summary = []

for item in items:
    task_id = item["task_id"]
    repo = item.get("repo", "")
    repo_path = Path(item.get("repo_path", ""))
    patch = item.get("patch", "")

    generated_test = TEST_ROOT / task_id / "test_solution.py"
    out_dir = OUT_ROOT / task_id

    buggy_repo = out_dir / "buggy_repo"
    fixed_repo = out_dir / "fixed_repo"

    print("\n" + "=" * 100)
    print("[TASK]", task_id)

    if not generated_test.exists():
        result = {
            "task_id": task_id,
            "repo": repo,
            "final_status": "MISSING_TEST",
            "buggy_status": None,
            "fixed_status": None,
        }
        summary.append(result)
        write(out_dir / "summary.json", json.dumps(result, indent=2))
        print("[SKIP] missing test:", generated_test)
        continue

    if not (repo_path / ".git").exists():
        result = {
            "task_id": task_id,
            "repo": repo,
            "final_status": "MISSING_REPO",
            "buggy_status": None,
            "fixed_status": None,
        }
        summary.append(result)
        write(out_dir / "summary.json", json.dumps(result, indent=2))
        print("[SKIP] missing repo:", repo_path)
        continue

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shutil.copytree(repo_path, buggy_repo, ignore=shutil.ignore_patterns(".git"))
    shutil.copytree(repo_path, fixed_repo, ignore=shutil.ignore_patterns(".git"))

    buggy_test = buggy_repo / "test_acr_generated.py"
    fixed_test = fixed_repo / "test_acr_generated.py"

    shutil.copy2(generated_test, buggy_test)
    shutil.copy2(generated_test, fixed_test)

    buggy_rc, buggy_out = run(
        ["python", "-m", "pytest", "-q", str(buggy_test)],
        cwd=buggy_repo,
        timeout=300,
    )
    write(out_dir / "buggy_pytest.log", buggy_out)

    if patch.strip():
        patch_rc, patch_out = apply_patch(fixed_repo, patch)
    else:
        patch_rc, patch_out = 1, "[NO PATCH FOUND IN METADATA]"

    write(out_dir / "patch_apply.log", patch_out)

    if patch_rc == 0:
        fixed_rc, fixed_out = run(
            ["python", "-m", "pytest", "-q", str(fixed_test)],
            cwd=fixed_repo,
            timeout=300,
        )
    else:
        fixed_rc = 999
        fixed_out = "[PATCH APPLY FAILED]\n" + patch_out

    write(out_dir / "fixed_pytest.log", fixed_out)

    buggy_status = "PASS" if buggy_rc == 0 else "FAIL"
    fixed_status = "PASS" if fixed_rc == 0 else "FAIL"

    if buggy_rc != 0 and fixed_rc == 0:
        final_status = "VALID_EXPOSES_BUG"
    elif buggy_rc == 0 and fixed_rc == 0:
        final_status = "PASS_BOTH_MISSED_BUG"
    elif buggy_rc != 0 and fixed_rc != 0:
        final_status = "FAIL_BOTH_INVALID_OR_ENV"
    else:
        final_status = "PASS_BUGGY_FAIL_FIXED_REGRESSION"

    result = {
        "task_id": task_id,
        "repo": repo,
        "generated_test": str(generated_test),
        "buggy_status": buggy_status,
        "fixed_status": fixed_status,
        "buggy_rc": buggy_rc,
        "fixed_rc": fixed_rc,
        "patch_rc": patch_rc,
        "final_status": final_status,
    }

    summary.append(result)
    write(out_dir / "summary.json", json.dumps(result, indent=2))

    print("[BUGGY]", buggy_status)
    print("[FIXED]", fixed_status)
    print("[FINAL]", final_status)

summary_path = OUT_ROOT / "acr_real_project_50_validation_summary.json"
write(summary_path, json.dumps(summary, indent=2))

print("\n" + "=" * 100)
print("Total tasks:", len(summary))
print("VALID_EXPOSES_BUG:", sum(1 for x in summary if x.get("final_status") == "VALID_EXPOSES_BUG"))
print("PASS_BOTH_MISSED_BUG:", sum(1 for x in summary if x.get("final_status") == "PASS_BOTH_MISSED_BUG"))
print("FAIL_BOTH_INVALID_OR_ENV:", sum(1 for x in summary if x.get("final_status") == "FAIL_BOTH_INVALID_OR_ENV"))
print("PASS_BUGGY_FAIL_FIXED_REGRESSION:", sum(1 for x in summary if x.get("final_status") == "PASS_BUGGY_FAIL_FIXED_REGRESSION"))
print("MISSING_TEST:", sum(1 for x in summary if x.get("final_status") == "MISSING_TEST"))
print("MISSING_REPO:", sum(1 for x in summary if x.get("final_status") == "MISSING_REPO"))
print("Summary:", summary_path)
