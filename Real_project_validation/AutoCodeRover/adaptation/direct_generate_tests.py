import argparse
import json
import os
import re
from pathlib import Path
from litellm import completion


def dataset_match(item, dataset):
    return (
        item.get("dataset") == dataset
        or f"/{dataset}/" in item.get("repo", "")
        or f"/{dataset}/" in item.get("issue_file", "")
    )


def count_tests(code):
    return len(re.findall(r"^\s*def\s+test_", code, re.MULTILINE))


def clean_code(text):
    text = text.strip()
    text = re.sub(r"^```(?:python|py)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip() + "\n"


parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True)
parser.add_argument("--metadata", default="custom_acr_tasks/metadata.jsonl")
parser.add_argument("--jsonl-out", required=True)
parser.add_argument("--py-out", default="generated_tests_direct")
parser.add_argument("--min-tests", type=int, default=14)
parser.add_argument("--limit", type=int, default=None)
args = parser.parse_args()

items = []
for line in Path(args.metadata).read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    item = json.loads(line)
    if dataset_match(item, args.dataset):
        items.append(item)

if args.limit:
    items = items[:args.limit]

out_jsonl = Path(args.jsonl_out)
if out_jsonl.exists():
    out_jsonl.unlink()

for item in items:
    task_id = item["task_id"]

    prompt = f"""
Generate pytest test cases only.

Functional requirement:
{item.get("requirement", "")}

Required signature:
{item.get("signature", "")}

Rules:
- Return only Python code.
- Do not use markdown.
- Generate executable pytest tests for the real repository described above.
- Use imports from the actual target repository, not from solution.py.
- Do not import from solution.
- Generate at least {args.min_tests} separate pytest test functions.
- Every test function must start with def test_.
- Do not modify source code.
- Focus on the bug described in the requirement/problem statement.
- The tests should fail on the buggy version and pass after the developer patch.
"""

    resp = completion(
        model=os.environ.get("ACR_LITELLM_MODEL", "deepseek/deepseek-chat"),
        messages=[{"role": "user", "content": prompt}],
        api_key=os.environ["OPENAI_API_KEY"],
        api_base=os.environ["OPENAI_API_BASE"],
        temperature=0.2,
    )

    code = clean_code(resp["choices"][0]["message"]["content"])
    test_count = count_tests(code)

    save_dir = Path(args.py_out) / args.dataset / task_id
    save_dir.mkdir(parents=True, exist_ok=True)

    test_path = save_dir / "test_solution.py"
    test_path.write_text(code, encoding="utf-8")

    record = {
        "dataset": args.dataset,
        "task_id": task_id,
        "requirement": item.get("requirement"),
        "signature": item.get("signature"),
        "generated_test_file": str(test_path),
        "test_count": test_count,
        "status": "generated_14plus" if test_count >= args.min_tests else "generated_less_than_14",
        "test_code": code,
    }

    with out_jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(task_id, record["status"], test_count, test_path)
