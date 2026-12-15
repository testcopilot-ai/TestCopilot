import json
import hashlib
import subprocess
from pathlib import Path
from collections import Counter

ROOT = Path.home() / "ScenarioGenerated"

COHORT = Path("final_matched_cohort/matched_43_tasks.jsonl")

TEST_ROOT = Path(
    "generated_tests_real_project_50_acr/real_project_50_same191"
)

rows = [
    json.loads(x)
    for x in COHORT.read_text().splitlines()
    if x.strip()
]

report = []
counts = Counter()

for item in rows:
    task = item["task_id"]
    acr = item["autocoderover"]
    tc = item["testcopilot"]

    test = TEST_ROOT / task / "test_solution.py"

    repo_path = Path(acr["repo_path"])
    commit = acr.get("base_commit", "")
    patch = acr.get("patch", "")
    test_patch = acr.get("test_patch", "")

    result = {
        "task_id": task,
        "repo": acr["repo"],
        "testcopilot_outcome": tc.get("valid_regression"),
        "test_exists": test.is_file(),
        "patch_available": bool(patch.strip()),
        "test_patch_available": bool(test_patch.strip()),
        "repo_cache_exists": repo_path.exists(),
        "base_commit": commit,
        "commit_available": False,
        "test_sha256": None,
        "patch_sha256": None,
        "issues": []
    }

    if test.is_file():
        result["test_sha256"] = hashlib.sha256(
            test.read_bytes()
        ).hexdigest()
    else:
        result["issues"].append("MISSING_GENERATED_TEST")

    if patch.strip():
        result["patch_sha256"] = hashlib.sha256(
            patch.encode()
        ).hexdigest()
    else:
        result["issues"].append("MISSING_DEVELOPER_PATCH")

    if not repo_path.exists():
        result["issues"].append("MISSING_REPOSITORY_CACHE")

    elif commit:
        p = subprocess.run(
            ["git", "-C", str(repo_path),
             "cat-file", "-e", f"{commit}^{{commit}}"],
            capture_output=True
        )

        result["commit_available"] = p.returncode == 0

        if p.returncode != 0:
            result["issues"].append("COMMIT_NOT_AVAILABLE")
    else:
        result["issues"].append("MISSING_BASE_COMMIT")

    if not result["issues"]:
        result["status"] = "READY_FOR_DEEP_AUDIT"
    else:
        result["status"] = "NEEDS_INVESTIGATION"

    counts[result["status"]] += 1
    report.append(result)

    print(
        task,
        "|", result["status"],
        "|", ", ".join(result["issues"]) or "Basic checks passed"
    )

Path("matched_43_preflight_v2.json").write_text(
    json.dumps(report, indent=2)
)

print("\n========== SUMMARY ==========")
print("Total:", len(report))

for status, count in counts.items():
    print(status, count)

print("\n========== MISSING PATCH TASKS ==========")

for r in report:
    if not r["patch_available"]:
        print(
            r["task_id"],
            "| test_patch:",
            r["test_patch_available"]
        )

print("\nSaved: matched_43_preflight_v2.json")
