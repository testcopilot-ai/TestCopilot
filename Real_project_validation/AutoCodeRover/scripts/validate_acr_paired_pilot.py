import os
import json
import hashlib
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime

ROOT = Path.home() / "ScenarioGenerated"
ACR = ROOT / "auto-code-rover"
RV = ROOT / "Real_project_validation"

META = ACR / "custom_acr_tasks/real_project_50_same191_acr_metadata.jsonl"

TEST_ROOT = ACR / (
    "generated_tests_real_project_50_acr/"
    "real_project_50_same191"
)

TC_SUMMARY = RV / (
    "TestCopilot_v4_final_consolidated_37_01/"
    "final_validation_summary.json"
)

OUT = ACR / (
    "acr_paired_pilot_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
)
OUT.mkdir(exist_ok=False)

TASKS = [
    "psf__requests-3718",
    "pallets__flask-5063",
    "astropy__astropy-14702",
]

metadata = {
    r["task_id"]: r
    for r in (
        json.loads(line)
        for line in META.read_text().splitlines()
        if line.strip()
    )
}

tc_data = {
    r["task_id"]: r
    for r in json.loads(TC_SUMMARY.read_text())
}

def sha256(data):
    return hashlib.sha256(data).hexdigest()

def run(cmd, cwd, log, timeout=300, env=None):
    print("[CMD]", " ".join(map(str, cmd)), flush=True)

    try:
        p = subprocess.run(
            list(map(str, cmd)),
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout,
            env=env
        )
        log.write_text(p.stdout or "")
        return p.returncode

    except subprocess.TimeoutExpired as e:
        output = e.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        log.write_text(output + "\n[TIMEOUT]")
        return 124

def classify(rc, xml_path):
    result = {
        "returncode": rc,
        "tests": 0,
        "passed": 0,
        "failures": 0,
        "errors": 0,
        "skipped": 0,
        "passed_ids": [],
        "failed_ids": [],
        "classification": "EXECUTION_ERROR"
    }

    if not xml_path.exists():
        return result

    cases = list(
        ET.parse(xml_path).getroot().iter("testcase")
    )

    result["tests"] = len(cases)

    for case in cases:
        node = (
            case.get("classname", "")
            + "::" + case.get("name", "")
        )

        if case.find("error") is not None:
            result["errors"] += 1
        elif case.find("failure") is not None:
            result["failures"] += 1
            result["failed_ids"].append(node)
        elif case.find("skipped") is not None:
            result["skipped"] += 1
        else:
            result["passed"] += 1
            result["passed_ids"].append(node)

    if result["errors"] > 0:
        return result

    if rc == 0 and result["passed"] > 0:
        result["classification"] = "PASS"
    elif rc == 1 and result["failures"] > 0:
        result["classification"] = "TEST_FAILURE"

    return result

summary = []

for task in TASKS:
    print("\n" + "=" * 70)
    print("TASK:", task, flush=True)

    work = OUT / task
    work.mkdir()

    result = {
        "task_id": task,
        "status": "INCONCLUSIVE",
        "strict_valid": None
    }

    try:
        m = metadata[task]
        tc = tc_data[task]

        source = Path(m["repo_path"])
        generated = TEST_ROOT / task / "test_solution.py"

        python = Path(tc["python_executable"])
        base_commit = tc["base_commit"]
        patch = m.get("patch", "")

        assert source.exists(), "Missing source repository"
        assert generated.is_file(), "Missing generated test"
        assert python.is_file(), "Missing Python interpreter"
        assert patch.strip(), "Missing official patch"

        # Pilot supports the recorded pytest-based tasks.
        assert tc.get("runner") == "pytest", (
            "Different runner requires separate handling"
        )

        test_bytes = generated.read_bytes()
        patch_bytes = patch.encode("utf-8")

        patch_hash = sha256(patch_bytes)
        expected_hash = tc.get("official_patch_sha256")

        assert expected_hash, (
            "Missing archived official patch hash"
        )

        assert patch_hash == expected_hash, (
            "Developer patch hash mismatch"
        )

        result.update({
            "repo": m.get("repo"),
            "base_commit": base_commit,
            "python_executable": str(python),
            "generated_test_sha256": sha256(test_bytes),
            "official_patch_sha256": patch_hash,
            "generated_test_source": str(generated)
        })

        patch_file = work / "official.patch"
        patch_file.write_bytes(patch_bytes)

        shutil.copy2(generated, work / "original_acr_test.py")

        outcomes = {}

        for side in ("buggy", "fixed"):
            checkout = work / side
            logs = work / (side + "_logs")
            logs.mkdir()

            rc = run(
                ["git", "clone", "--quiet",
                 "--no-hardlinks", "--no-checkout",
                 source, checkout],
                work, logs / "clone.log"
            )
            assert rc == 0, "Clone failed"

            rc = run(
                ["git", "checkout", "--detach", base_commit],
                checkout, logs / "checkout.log"
            )
            assert rc == 0, "Buggy revision unavailable"

            if side == "fixed":
                rc = run(
                    ["git", "apply", "--check", patch_file],
                    checkout, logs / "patch_check.log"
                )
                assert rc == 0, "Patch verification failed"

                rc = run(
                    ["git", "apply", patch_file],
                    checkout, logs / "patch_apply.log"
                )
                assert rc == 0, "Patch application failed"

            test_dir = checkout / "tests/testcopilot_generated"
            test_dir.mkdir(parents=True, exist_ok=True)

            test_file = test_dir / "test_acr_generated.py"
            test_file.write_bytes(test_bytes)

            assert sha256(test_file.read_bytes()) == (
                result["generated_test_sha256"]
            )

            env = os.environ.copy()
            env.pop("PYTHONHOME", None)

            env["PATH"] = (
                str(python.parent) + os.pathsep + env["PATH"]
            )

            env["CONDA_PREFIX"] = str(python.parent.parent)

            env["PYTHONPATH"] = os.pathsep.join([
                str(checkout),
                str(checkout / "src")
            ])

            xml = logs / "junit.xml"

            rc = run(
                [
                    python, "-m", "pytest",
                    "-q", "-p", "no:cacheprovider",
                    f"--junitxml={xml}",
                    test_file
                ],
                checkout,
                logs / "pytest.log",
                timeout=300,
                env=env
            )

            outcomes[side] = classify(rc, xml)
            result[side] = outcomes[side]

        buggy = outcomes["buggy"]
        fixed = outcomes["fixed"]

        failed_on_buggy = set(buggy["failed_ids"])
        passed_on_fixed = set(fixed["passed_ids"])

        if (
            buggy["classification"] == "TEST_FAILURE"
            and fixed["classification"] == "PASS"
            and failed_on_buggy.issubset(passed_on_fixed)
        ):
            result["status"] = "VALID_REGRESSION_CANDIDATE"
            result["strict_valid"] = True

        elif (
            buggy["classification"] == "EXECUTION_ERROR"
            or fixed["classification"] == "EXECUTION_ERROR"
        ):
            result["status"] = "EXECUTION_ERROR"

        else:
            result["status"] = "NOT_VALID_REGRESSION"
            result["strict_valid"] = False

    except Exception as e:
        result["error"] = str(e)

    (work / "summary.json").write_text(
        json.dumps(result, indent=2)
    )

    summary.append(result)
    print("[RESULT]", json.dumps(result, indent=2))

    (OUT / "pilot_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

print("\n===== PILOT SUMMARY =====")

for row in summary:
    print(
        row["task_id"],
        row["status"],
        row.get("error", "")
    )

print("\nOUTPUT DIRECTORY:", OUT)
