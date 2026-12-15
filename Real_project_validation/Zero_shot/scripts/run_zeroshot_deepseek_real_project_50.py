import os
import json
import subprocess
from pathlib import Path
from openai import OpenAI

ROOT = Path.home() / "ScenarioGenerated"

TASK_ROOT = ROOT / "Real_project_validation" / "real_project_tasks_50_repaired"
OUT_ROOT = ROOT / "zeroshot_deepseek_real_project_output"

OUT_ROOT.mkdir(parents=True, exist_ok=True)

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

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

def clean_code(text):
    text = text.strip()
    if text.startswith("```python"):
        text = text[len("```python"):].strip()
    if text.startswith("```"):
        text = text[len("```"):].strip()
    if text.endswith("```"):
        text = text[:-3].strip()
    return text

tasks = sorted([p for p in TASK_ROOT.iterdir() if p.is_dir()])

print("Task root:", TASK_ROOT)
print("Output root:", OUT_ROOT)
print("Total tasks:", len(tasks))

for task_dir in tasks:
    meta = read_meta(task_dir)
    repo_path = Path(meta.get("repo_path", ""))

    if not (repo_path / ".git").exists():
        print("[SKIP missing repo]", task_dir.name, repo_path)
        continue

    out_dir = OUT_ROOT / task_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_path = out_dir / "zeroshot_prompt.txt"
    test_path = out_dir / "test_zeroshot_generated.py"

    prompt = build_prompt(meta)
    prompt_path.write_text(prompt, encoding="utf-8")

    print()
    print("=" * 80)
    print("[TASK]", task_dir.name)
    print("[PROMPT]", prompt_path)
    print("[OUTPUT]", test_path)

    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
        )

        code = response.choices[0].message.content
        test_path.write_text(clean_code(code), encoding="utf-8")
        print("[SAVED]", test_path)

    except Exception as e:
        print("[FAILED]", task_dir.name, e)

print()
print("Done. DeepSeek zero-shot tests saved in:", OUT_ROOT)
