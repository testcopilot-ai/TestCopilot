import ast
import csv
import json
import os
import re
import sys
import shutil
import tempfile
import subprocess
import argparse
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

from openai import OpenAI

ROOT = Path.home() / "ScenarioGenerated"
OUT = ROOT / "zeroshot_missing7_results"
OUT.mkdir(exist_ok=True)

META = ROOT / "auto-code-rover/Autocoderover2/final_50"

parser = argparse.ArgumentParser()
parser.add_argument("--check-only", action="store_true")
parser.add_argument("--model", default="deepseek-chat")
parser.add_argument("--temperature", type=float, default=0.2)
args = parser.parse_args()

def load(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

gen = {
    r["task_id"]: r
    for r in load(META / "generation_metadata.jsonl")
}

val = {
    r["task_id"]: r
    for r in load(META / "validation_metadata.jsonl")
}

with open(
    ROOT / "final_replaced_50_validation_results.csv",
    encoding="utf-8-sig"
) as f:
    final = {r["instance_id"] for r in csv.DictReader(f)}

with open(
    ROOT / "Zero_Shot_DeepSeek/task_level_results.csv",
    encoding="utf-8-sig"
) as f:
    old = {
        re.sub(r"^\d+_", "", r["task"])
        for r in csv.DictReader(f)
    }

assert len(final) == len(gen) == len(val) == 50
assert final == set(gen) == set(val)

missing = sorted(final - old)
assert len(missing) == 7, missing

FIXED = {
    "django__django-11133":
        "9aa56cb0d5dede7fc176a46c745dfd3dacdad773",
    "django_32332":
        "7cba92ec55a5d05450261f375830619870ca84fa",
    "django_32347":
        "1adc09064f88b69b3b565b57502f2a0a32b5f3a8"
}

def git_check(repo, commit):
    if not repo.is_dir() or not commit:
        return False

    return subprocess.run(
        ["git", "-C", str(repo), "cat-file",
         "-e", commit + "^{commit}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    ).returncode == 0

def find_repo(task, meta):
    repo_name = meta["repo"].replace("/", "__")

    candidates = [
        Path(meta.get("repo_path") or "/nonexistent"),
        ROOT / "Real_project_validation/repo_cache" / repo_name,
        ROOT / "real_project_repos" / task,
        ROOT / "real_project_repos" / task.replace(
            "django__django-", "django_"
        )
    ]

    commits = [meta["base_commit"]]

    if task in FIXED:
        commits.append(FIXED[task])

    for repo in candidates:
        if all(git_check(repo, c) for c in commits):
            return repo

    raise RuntimeError("Required Git revisions unavailable")

def get_python(task):
    if "pvlib" in task:
        candidates = [
            os.environ.get("PVLIB_PYTHON", ""),
            str(ROOT / "Real_project_validation/"
                "TestCopilot_v4_compat_envs/pvlib/bin/python3.9")
        ]
    else:
        envname = "setup_django_" + task.split("-")[-1].split("_")[-1]
        candidates = [
            os.environ.get("DJANGO_PYTHON", ""),
            str(Path.home() / "miniconda3/envs" / envname / "bin/python")
        ]

    candidates.append(sys.executable)

    for name in candidates:
        if name and Path(name).is_file():
            rc = subprocess.run(
                [name, "-c", "import pytest"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            ).returncode

            if rc == 0:
                return name

    raise RuntimeError("No Python environment with pytest")

def build_prompt(task, meta, requirement):
    return f"""
You are given a real Python repository bug-fixing task.

Task ID:
{task}

Repository:
{meta['repo']}

Repository path:
{meta.get('repo_path', '')}

Problem statement:
{requirement}

Developer patch:
{meta.get('patch', '')}

Reference test patch, if available:
{meta.get('test_patch', '')}

Your task:
Generate pytest test cases that expose the bug in the buggy
version and pass after the fix.

Rules:
1. Generate only executable pytest tests.
2. Do not modify source code.
3. Do not use the reference test patch directly.
4. Write tests that check externally visible buggy behavior.
5. Prefer small focused tests.
6. Use imports from the target repository.
7. Return only Python test code.
"""

def clean_code(text):
    text = text.strip()
    text = re.sub(r"^```(?:python)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()

def command(cmd, cwd=None, timeout=600, env=None):
    return subprocess.run(
        [str(x) for x in cmd],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=timeout
    )

def checked(cmd, cwd=None):
    p = command(cmd, cwd=cwd)

    if p.returncode:
        raise RuntimeError(p.stdout[-1500:])

    return p

def read_junit(path):
    if not path.exists():
        return {}

    result = {}

    for t in ET.parse(path).iter("testcase"):
        key = t.attrib.get("classname", "") + "::" + t.attrib["name"]

        status = "PASS"

        for tag, label in [
            ("failure", "FAIL"),
            ("error", "ERROR"),
            ("skipped", "SKIP")
        ]:
            if t.find(tag) is not None:
                status = label
                break

        result[key] = status

    return result

prepared = []

print("FINAL COHORT:", len(final))
print("HISTORICAL COMMON TASKS:", len(final & old))
print("MISSING TASKS:", len(missing))

for task in missing:
    try:
        repo = find_repo(task, val[task])
        python = get_python(task)
        prepared.append((task, repo, python))
        print(task, "| READY |", python)
    except Exception as e:
        print(task, "| BLOCKED |", str(e))

if args.check_only:
    sys.exit(0 if len(prepared) == 7 else 1)

assert len(prepared) == 7, "Resolve preflight blockers first"

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com"
)

results = []

for task, repo, python in prepared:
    print("\n===== ", task, " =====", flush=True)

    d = OUT / task
    d.mkdir(exist_ok=True)
    meta = val[task]

    result = {
        "task_id": task,
        "status": "UNRESOLVED",
        "strict_execution_candidate": 0,
        "model": args.model,
        "temperature": args.temperature,
        "base_commit": meta["base_commit"],
        "python": python,
        "repo_path": str(repo),
        "protocol": "historical_patch_informed_zero_shot"
    }

    try:
        test_file = d / "test_solution.py"

        # Reuse generated artifact if this task has already run.
        if not test_file.exists():
            prompt = build_prompt(
                task, meta, gen[task]["requirement"]
            )

            (d / "prompt.txt").write_text(prompt)

            response = client.chat.completions.create(
                model=args.model,
                temperature=args.temperature,
                messages=[{"role": "user", "content": prompt}]
            )

            code = clean_code(response.choices[0].message.content)
            test_file.write_text(code)

            (d / "model_response.json").write_text(
                response.model_dump_json(indent=2)
            )

        try:
            ast.parse(test_file.read_text())
        except SyntaxError:
            result["status"] = "INVALID_GENERATED_SYNTAX"
            raise

        result["test_sha256"] = hashlib.sha256(
            test_file.read_bytes()
        ).hexdigest()

        with tempfile.TemporaryDirectory(prefix="zero7_") as td:
            temp = Path(td)
            recorded = {}

            for side in ("buggy", "fixed"):
                work = temp / side

                checked([
                    "git", "clone", "--shared",
                    "--no-checkout", "--quiet", repo, work
                ])

                commit = meta["base_commit"]

                if side == "fixed" and task in FIXED:
                    commit = FIXED[task]

                checked([
                    "git", "-C", work,
                    "checkout", "--detach", "--quiet", commit
                ])

                if side == "fixed" and task not in FIXED:
                    patch = temp / "developer.diff"
                    patch.write_text(meta["patch"])

                    checked(["git", "-C", work,
                             "apply", "--check", patch])

                    checked(["git", "-C", work,
                             "apply", patch])

                dst = work / "test_zeroshot_generated.py"
                shutil.copy2(test_file, dst)

                xml = d / f"{side}.xml"

                if xml.exists():
                    xml.unlink()

                env = os.environ.copy()

                for key in (
                    "OPENAI_API_KEY", "DEEPSEEK_API_KEY",
                    "HF_TOKEN", "GITHUB_TOKEN"
                ):
                    env.pop(key, None)

                env["PYTHONPATH"] = str(work)

                if "django" in task:
                    env["PYTHONPATH"] += ":" + str(work / "tests")
                    env["DJANGO_SETTINGS_MODULE"] = "test_sqlite"

                p = command(
                    [python, "-m", "pytest", "-q",
                     dst, "--junitxml", xml.resolve()],
                    cwd=work, timeout=600, env=env
                )

                (d / f"{side}_pytest.log").write_text(p.stdout)

                recorded[side] = read_junit(xml)
                result[f"{side}_rc"] = p.returncode

            buggy = recorded["buggy"]
            fixed = recorded["fixed"]

            result["buggy_outcomes"] = buggy
            result["fixed_outcomes"] = fixed

            strict = (
                bool(buggy)
                and set(buggy) == set(fixed)
                and result["buggy_rc"] == 1
                and result["fixed_rc"] == 0
                and "FAIL" in buggy.values()
                and all(x in ("PASS", "FAIL") for x in buggy.values())
                and all(x == "PASS" for x in fixed.values())
            )

            result["strict_execution_candidate"] = int(strict)

            if strict:
                result["status"] = "STRICT_EXECUTION_CANDIDATE"
            elif not buggy or not fixed or any(
                x in ("ERROR", "SKIP")
                for x in list(buggy.values()) + list(fixed.values())
            ):
                result["status"] = "UNRESOLVED"
            else:
                result["status"] = "NO_STRICT_REGRESSION"

    except Exception as e:
        result["error"] = str(e)

    (d / "summary.json").write_text(json.dumps(result, indent=2))
    results.append(result)

    print(task, result["status"], flush=True)

(OUT / "summary.json").write_text(json.dumps(results, indent=2))

with (OUT / "task_level_results.csv").open("w") as f:
    fields = [
        "task_id", "status", "buggy_rc", "fixed_rc",
        "strict_execution_candidate", "error"
    ]
    writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(results)

print("\nTasks:", len(results))
print("Strict execution candidates:",
      sum(r["strict_execution_candidate"] for r in results))
print("Results:", OUT)
