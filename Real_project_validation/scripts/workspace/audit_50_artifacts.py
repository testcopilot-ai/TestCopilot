import csv
from pathlib import Path
from collections import defaultdict

base = Path("Real_project_validation")
csv_file = base / "task_selection" / "swebench_balanced_50_LOCAL.csv"

with csv_file.open(encoding="utf-8-sig", newline="") as f:
    tasks = list(csv.DictReader(f))

roots = [
    p for p in base.iterdir()
    if p.is_dir() and (
        p.name.startswith("outputs_50") or
        p.name.startswith("run_logs_50")
    )
]

artifacts = defaultdict(list)

wanted = {
    "generated_test.py",
    "generated_test_initial.py",
    "run_generation_summary.json",
    "generation_stdout.txt",
    "summary.json",
    "fixed_summary.json"
}

for root in roots:
    for p in root.rglob("*"):
        if not p.is_file():
            continue

        if p.name not in wanted and not (
            p.name.startswith("generated_test_after_repair_round_")
            and p.suffix == ".py"
        ):
            continue

        for task in tasks:
            tid = task["instance_id"]
            if tid in str(p):
                artifacts[(tid, root.name)].append(
                    str(p.relative_to(base))
                )
                break

output = base / "artifact_audit_50.csv"
if output.exists():
    output = base / "artifact_audit_50_v2.csv"

rows = []

for task in tasks:
    tid = task["instance_id"]
    record = {
        "instance_id": tid,
        "repo": task.get("repo", "")
    }

    for root in roots:
        found = artifacts[(tid, root.name)]

        record[root.name + "_files"] = len(found)
        record[root.name + "_paths"] = " ; ".join(found)

    rows.append(record)

with output.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("TOTAL ORIGINAL TASKS:", len(tasks))
print("\n===== ARTIFACT COUNTS =====")

for root in roots:
    generated = sum(
        any(Path(p).name == "generated_test.py"
            for p in artifacts[(t["instance_id"], root.name)])
        for t in tasks
    )

    logs = sum(
        any(Path(p).name == "generation_stdout.txt"
            for p in artifacts[(t["instance_id"], root.name)])
        for t in tasks
    )

    print(root.name)
    print("Tasks with generated_test.py:", generated)
    print("Tasks with generation logs:", logs)

print("\nAUDIT SAVED:", output)
print("Existing experiment files were not modified.")
