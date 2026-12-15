import ast
import json
from pathlib import Path
from collections import Counter

META = Path("custom_acr_tasks/real_project_50_same191_acr_metadata.jsonl")
TEST_ROOT = Path(
    "generated_tests_real_project_50_acr/real_project_50_same191"
)

rows = [
    json.loads(x)
    for x in META.read_text().splitlines()
    if x.strip()
]

print("TOTAL TASKS:", len(rows))

summary = Counter()
report = []

for row in rows:
    task = row["task_id"]
    repo = row["repo"]
    repo_name = repo.split("/")[-1].replace("-", "_")

    test = TEST_ROOT / task / "test_solution.py"

    item = {
        "task_id": task,
        "repo": repo,
        "test_exists": test.exists(),
        "imports": [],
        "expected_package": repo_name,
        "status": "MISSING_TEST"
    }

    if test.exists():
        try:
            tree = ast.parse(test.read_text(errors="replace"))

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    item["imports"].extend(
                        a.name for a in node.names
                    )
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        item["imports"].append(node.module)

            # Manual inspection is required for ambiguous cases.
            item["status"] = (
                "EXPECTED_PACKAGE_IMPORT"
                if any(
                    x.split(".")[0] == repo_name
                    for x in item["imports"]
                )
                else "REVIEW_PACKAGE_IMPORTS"
            )

        except Exception as e:
            item["status"] = "PARSE_ERROR"
            item["error"] = str(e)

    summary[item["status"]] += 1
    report.append(item)

    print(
        task,
        "|", repo,
        "|", item["status"],
        "|", ", ".join(item["imports"][:12])
    )

Path("acr_generated_test_import_audit.json").write_text(
    json.dumps(report, indent=2)
)

print("\n========== AUDIT SUMMARY ==========")
for status, count in summary.items():
    print(status, count)

print("\nSaved: acr_generated_test_import_audit.json")
