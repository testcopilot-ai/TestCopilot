import json
import csv
import random
from pathlib import Path
from collections import defaultdict

random.seed(42)

ROOT = Path.home() / "ScenarioGenerated"
TARGET_TOTAL = 50

SEARCH_ROOTS = [
    ROOT,
    ROOT / "SWE-bench",
    ROOT / "Real_project_validation",
]

def normalize_repo(instance_id, item):
    repo = item.get("repo") or item.get("repository") or ""
    if repo:
        return repo

    # Infer from SWE-bench instance_id, e.g. django__django-11133.
    if "__" in instance_id:
        left = instance_id.split("-", 1)[0]
        parts = left.split("__")
        if len(parts) == 2:
            return f"{parts[0]}/{parts[1]}"
    return "unknown"

def add_item(items, instance_id, data):
    if not instance_id:
        return
    repo = normalize_repo(instance_id, data)
    items[instance_id] = {
        "instance_id": instance_id,
        "repo": repo,
        "base_commit": data.get("base_commit", ""),
        "problem_statement": data.get("problem_statement", data.get("issue", "")),
    }

def load_json_file(path, items):
    try:
        data = json.loads(path.read_text(errors="ignore"))
    except Exception:
        return

    if isinstance(data, dict):
        # tasks_map style: {instance_id: {...}}
        for k, v in data.items():
            if isinstance(v, dict):
                instance_id = v.get("instance_id", k)
                add_item(items, instance_id, v)

        # single task metadata style
        if "instance_id" in data:
            add_item(items, data["instance_id"], data)

    elif isinstance(data, list):
        for v in data:
            if isinstance(v, dict):
                instance_id = v.get("instance_id") or v.get("task_id") or v.get("id")
                add_item(items, instance_id, v)

def load_jsonl_file(path, items):
    try:
        for line in path.read_text(errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                v = json.loads(line)
            except Exception:
                continue
            if isinstance(v, dict):
                instance_id = v.get("instance_id") or v.get("task_id") or v.get("id")
                add_item(items, instance_id, v)
    except Exception:
        return

def load_csv_file(path, items):
    try:
        with path.open(newline="", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                instance_id = row.get("instance_id") or row.get("task_id") or row.get("id")
                add_item(items, instance_id, row)
    except Exception:
        return

items = {}

candidate_files = []
for root in SEARCH_ROOTS:
    if root.exists():
        candidate_files.extend(root.rglob("*.json"))
        candidate_files.extend(root.rglob("*.jsonl"))
        candidate_files.extend(root.rglob("*.csv"))

print(f"[INFO] candidate metadata files found: {len(candidate_files)}")

for path in candidate_files:
    name = path.name.lower()
    if path.suffix == ".json":
        load_json_file(path, items)
    elif path.suffix == ".jsonl":
        load_jsonl_file(path, items)
    elif path.suffix == ".csv":
        load_csv_file(path, items)

print(f"[INFO] unique instances found: {len(items)}")

if not items:
    raise RuntimeError("No local SWE-bench instances found. You need to download/copy the SWE-bench metadata first.")

by_repo = defaultdict(list)
for item in items.values():
    by_repo[item["repo"]].append(item)

print("\n[AVAILABLE REPOSITORIES]")
for repo, repo_items in sorted(by_repo.items(), key=lambda x: (-len(x[1]), x[0])):
    print(f"{repo}: {len(repo_items)}")

repos = [r for r in by_repo if r != "unknown"]
if not repos:
    repos = list(by_repo.keys())

selected = []
selected_ids = set()

# First pass: take at least one from each repository.
for repo in sorted(repos):
    repo_items = by_repo[repo][:]
    random.shuffle(repo_items)
    if repo_items and len(selected) < TARGET_TOTAL:
        item = repo_items[0]
        selected.append(item)
        selected_ids.add(item["instance_id"])

# Fill remaining fairly across repos.
while len(selected) < TARGET_TOTAL:
    added = False
    for repo in sorted(repos):
        repo_items = by_repo[repo][:]
        random.shuffle(repo_items)
        for item in repo_items:
            if item["instance_id"] not in selected_ids:
                selected.append(item)
                selected_ids.add(item["instance_id"])
                added = True
                break
        if len(selected) >= TARGET_TOTAL:
            break
    if not added:
        break

out_dir = ROOT / "Real_project_validation" / "task_selection"
out_dir.mkdir(parents=True, exist_ok=True)

out_csv = out_dir / f"swebench_balanced_{len(selected)}_LOCAL.csv"

fields = ["instance_id", "repo", "base_commit", "problem_statement"]

with out_csv.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for item in selected:
        writer.writerow({k: item.get(k, "") for k in fields})

print(f"\n[WROTE] {out_csv}")
print(f"[SELECTED] {len(selected)}")

summary = defaultdict(int)
for item in selected:
    summary[item["repo"]] += 1

print("\n[SELECTED BY REPOSITORY]")
for repo, n in sorted(summary.items(), key=lambda x: (-x[1], x[0])):
    print(f"{repo}: {n}")

if len(selected) < TARGET_TOTAL:
    print(f"\n[WARNING] Only selected {len(selected)} instances because local metadata does not contain {TARGET_TOTAL} usable instances.")
