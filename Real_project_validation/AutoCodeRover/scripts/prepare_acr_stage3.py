import json
import csv
import ast
import hashlib
import shutil
from pathlib import Path
from datetime import datetime

ROOT = Path.home() / "ScenarioGenerated"
ACR = ROOT / "auto-code-rover"
RV = ROOT / "Real_project_validation"

EVAL = ACR / "final_matched_cohort/final_matched_34_evaluation.jsonl"
ACR_META = ACR / "custom_acr_tasks/real_project_50_same191_acr_metadata.jsonl"
TEST_ROOT = ACR / "generated_tests_real_project_50_acr/real_project_50_same191"
TASK_ROOT = RV / "checkout_ready_tasks_v2"

PYMAP = RV / "TestCopilot_v4_compat_envs/verified_python_map.json"
VALIDATOR = ROOT / "tools/testcopilot_v4_env_recovery/validate_offline_final_v4_env.py"

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

STAGING = ACR / f"acr_stage3_staging_34_{stamp}"
STAGE2 = STAGING / "stage2"
MANIFEST = STAGING / "acr_stage2_compatible_manifest.csv"

if not EVAL.is_file() or not ACR_META.is_file():
    raise SystemExit("Missing evaluation cohort or ACR metadata.")

if not PYMAP.is_file():
    raise SystemExit(f"Missing Python map: {PYMAP}")

if not VALIDATOR.is_file():
    raise SystemExit(f"Missing validator: {VALIDATOR}")

evaluation = [
    json.loads(x)
    for x in EVAL.read_text().splitlines()
    if x.strip()
]

acr_metadata = {
    x["task_id"]: x
    for x in (
        json.loads(line)
        for line in ACR_META.read_text().splitlines()
        if line.strip()
    )
}

if len(evaluation) != 34:
    raise SystemExit(f"Expected 34 tasks, found {len(evaluation)}")

rows = []
errors = []

for item in evaluation:
    task = item["task_id"]

    print("\nChecking:", task)

    acr = acr_metadata.get(task)
    if not acr:
        errors.append((task, "Missing ACR metadata"))
        continue

    candidates = list(
        TASK_ROOT.glob(f"*{task}*/metadata.json")
    )

    if len(candidates) != 1:
        errors.append((task, f"Original metadata matches: {len(candidates)}"))
        continue

    metadata_file = candidates[0]
    tc = json.loads(metadata_file.read_text())

    test_file = TEST_ROOT / task / "test_solution.py"

    if not test_file.is_file():
        errors.append((task, "Missing ACR test_solution.py"))
        continue

    if not tc.get("patch", "").strip():
        errors.append((task, "Original developer patch missing"))
        continue

    if not acr.get("patch", "").strip():
        errors.append((task, "ACR developer patch missing"))
        continue

    if tc.get("base_commit") != acr.get("base_commit"):
        errors.append((task, "Base commit mismatch"))
        continue

    if tc.get("patch") != acr.get("patch"):
        errors.append((task, "Developer patch mismatch"))
        continue

    if tc.get("repo") != acr.get("repo"):
        errors.append((task, "Repository mismatch"))
        continue

    test_bytes = test_file.read_bytes()

    try:
        ast.parse(test_bytes.decode("utf-8-sig"))
    except Exception as exc:
        errors.append((task, f"Test syntax error: {exc}"))
        continue

    output_dir = STAGE2 / task
    output_dir.mkdir(parents=True, exist_ok=False)

    staged_test = output_dir / "test_final.py"
    staged_test.write_bytes(test_bytes)

    digest = hashlib.sha256(test_bytes).hexdigest()

    rows.append({
        "task_id": task,
        "source_task_dir": str(metadata_file.parent),
        "generation_dir": str(test_file.parent),
        "output_dir": str(output_dir),
        "status": "ACR_STAGED",
        "buggy_classification": "NOT_EVALUATED",
        "test_sha256": digest,
        "repair_rounds": "0",
        "error": ""
    })

if errors:
    print("\nPREFLIGHT ERRORS:")
    for task, reason in errors:
        print(task, "|", reason)
    raise SystemExit("Preflight failed. No validation should be started.")

fields = list(rows[0].keys())

with MANIFEST.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("\n========== STAGING SUMMARY ==========")
print("Tasks staged:", len(rows))
print("Manifest:", MANIFEST)
print("Staging:", STAGING)
print("Python map:", PYMAP)

# Save exact provenance for reproducibility.
provenance = {
    "task_count": len(rows),
    "manifest": str(MANIFEST),
    "python_map": str(PYMAP),
    "validator": str(VALIDATOR),
    "test_source": str(TEST_ROOT),
    "staging_time": stamp,
    "test_hashes": {
        r["task_id"]: r["test_sha256"] for r in rows
    }
}

(STAGING / "staging_provenance.json").write_text(
    json.dumps(provenance, indent=2)
)

print("Staging completed. No tests executed.")
