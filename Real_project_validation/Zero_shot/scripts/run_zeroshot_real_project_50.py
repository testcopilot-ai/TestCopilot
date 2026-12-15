import json
import subprocess
from pathlib import Path

ROOT = Path.home() / "ScenarioGenerated"

TASK_ROOT = ROOT / "Real_project_validation" / "real_project_tasks_50_repaired"
OUT_ROOT = ROOT / "zeroshot_real_project_output"

OUT_ROOT.mkdir(parents=True, exist_ok=True)

def read_meta(task_dir):
    meta_path = task_dir / "metadata.json"
    return json.loads(meta_path.read_text(errors="ignore"))

def build_prompt(meta):
    repo = meta.get("repo", "")
    task_id = meta.get("task_id") or meta.get("instance_id") or meta.get("id", "")
    problem = meta.get("problem_statement", "")
    patch = meta.get("patch", "")
    test_patch = meta.get("test_patch", "")
    repo_path = meta.get("repo_path", "")

    return f"""
You are given a real Python repository bug-fixing task.

Task ID:
{task_id}

Repository:
{repo}

Repository path:
{repo_path}

Problem statement:
{problem}

Developer patch:
{patch}

Reference test patch, if available:
{test_patch}

Your task:
Generate pytest test cases that expose the bug in the buggy version and pass after the fix.

Rules:
1. Generate only executable pytest tests.
2. Do not modify source code.
3. Do not use the reference test patch directly.
4. Write tests that check the externally visible buggy behavior.
5. Prefer small focused tests.
6. Use imports from the target repository.
7. Return only Python test code.
"""

def run_cmd(cmd, cwd=None):
    print("[CMD]", " ".join(cmd))
    return subprocess.run(cmd, cwd=cwd, text=True).returncode

tasks = sorted([p for p in TASK_ROOT.iterdir() if p.is_dir()])

print("Task root:", TASK_ROOT)
print("Output root:", OUT_ROOT)
print("Total tasks:", len(tasks))

for task_dir in tasks:
    meta = read_meta(task_dir)
    task_id = meta.get("task_id") or meta.get("instance_id") or meta.get("id") or task_dir.name
    repo_path = Path(meta.get("repo_path", ""))

    if not (repo_path / ".git").exists():
        print("[SKIP missing repo]", task_dir.name, repo_path)
        continue

    out_dir = OUT_ROOT / task_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_path = out_dir / "zeroshot_prompt.txt"
    test_path = out_dir / "test_zeroshot_generated.py"

    prompt_path.write_text(build_prompt(meta), encoding="utf-8")

    print()
    print("=" * 80)
    print("[TASK]", task_dir.name)
    print("[PROMPT]", prompt_path)
    print("[OUTPUT]", test_path)

    # Replace this command with your own LLM command if different.
    # This uses the OpenAI CLI style if available.
    cmd = [
        "python", "-m", "openai", "api", "chat.completions.create",
        "-m", "gpt-4o-mini",
        "-g", "user", str(prompt_path),
    ]

    rc = run_cmd(cmd)

    if rc != 0:
        print("[WARN] LLM command failed. Prompt saved only:", prompt_path)
        continue

print()
print("Done. Zero-shot prompts saved in:", OUT_ROOT)
