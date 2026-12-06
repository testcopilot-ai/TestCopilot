import csv
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path.home() / "ScenarioGenerated"
RESULT = ROOT / "Real_project_validation" / "task_selection" / "validation_results_50.csv"
GEN_SUMMARY = ROOT / "Real_project_validation" / "task_selection" / "generation_ready_summary_50.csv"

OUT_MD = ROOT / "Real_project_validation" / "task_selection" / "real_project_validation_final_summary.md"
OUT_CSV = ROOT / "Real_project_validation" / "task_selection" / "real_project_validation_final_table.csv"

rows = list(csv.DictReader(RESULT.open()))
gen_rows = list(csv.DictReader(GEN_SUMMARY.open()))

total = len(rows)
generated = sum(1 for r in gen_rows if r["generated_test"] == "True")
syntax_ok = sum(1 for r in gen_rows if r["syntax_ok"] == "TRUE")
ready = sum(1 for r in gen_rows if r["ready_for_validation"] == "True")
skipped = sum(1 for r in rows if r["buggy_status"] == "NOT_RUN")
valid = sum(1 for r in rows if r["valid_regression"] == "TRUE")
pass_buggy = sum(1 for r in rows if r["buggy_status"] == "PASS_ON_BUGGY")
fail_fixed = sum(1 for r in rows if r["fixed_status"] == "FAIL_ON_FIXED")

by_repo = defaultdict(lambda: {
    "instances": 0,
    "generated_tests": 0,
    "valid": 0,
    "not_run": 0,
    "pass_on_buggy": 0,
    "fail_on_fixed": 0,
})

for r in rows:
    repo = r["repo"]
    by_repo[repo]["instances"] += 1
    by_repo[repo]["generated_tests"] += int(r["generated_tests"] or 0)
    by_repo[repo]["valid"] += 1 if r["valid_regression"] == "TRUE" else 0
    by_repo[repo]["not_run"] += 1 if r["buggy_status"] == "NOT_RUN" else 0
    by_repo[repo]["pass_on_buggy"] += 1 if r["buggy_status"] == "PASS_ON_BUGGY" else 0
    by_repo[repo]["fail_on_fixed"] += 1 if r["fixed_status"] == "FAIL_ON_FIXED" else 0

table_rows = []
for repo, v in sorted(by_repo.items()):
    table_rows.append({
        "Repository": repo,
        "Instances": v["instances"],
        "Generated Tests": v["generated_tests"],
        "Valid Regression": v["valid"],
        "Skipped": v["not_run"],
        "Pass on Buggy": v["pass_on_buggy"],
        "Fail on Fixed": v["fail_on_fixed"],
    })

with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
    writer.writeheader()
    writer.writerows(table_rows)

valid_cases = [r for r in rows if r["valid_regression"] == "TRUE"]

md = []
md.append("# Real-Project Validation Summary\n")
md.append("## Overall Results\n")
md.append(f"- Selected bug instances: {total}\n")
md.append(f"- Generated test files: {generated}/{total} ({generated/total*100:.1f}%)\n")
md.append(f"- Syntax-valid generated test files: {syntax_ok}/{total} ({syntax_ok/total*100:.1f}%)\n")
md.append(f"- Ready/validated generated tests: {ready}/{total} ({ready/total*100:.1f}%)\n")
md.append(f"- Skipped/not run: {skipped}/{total} ({skipped/total*100:.1f}%)\n")
md.append(f"- Confirmed valid regression tests: {valid}/{ready} validated ({valid/ready*100:.1f}%)\n")
md.append(f"- Confirmed valid regression tests over all selected: {valid}/{total} ({valid/total*100:.1f}%)\n")
md.append(f"- Weak tests passing on buggy version: {pass_buggy}\n")
md.append(f"- Tests still failing on fixed version: {fail_fixed}\n")

md.append("\n## Valid Regression Cases\n")
for r in valid_cases:
    md.append(f"- {r['task_name']} ({r['repo']}), generated tests: {r['generated_tests']}\n")

md.append("\n## Repository-Level Results\n")
md.append("| Repository | Instances | Generated Tests | Valid Regression | Skipped | Pass on Buggy | Fail on Fixed |\n")
md.append("|---|---:|---:|---:|---:|---:|---:|\n")
for tr in table_rows:
    md.append(
        f"| {tr['Repository']} | {tr['Instances']} | {tr['Generated Tests']} | "
        f"{tr['Valid Regression']} | {tr['Skipped']} | {tr['Pass on Buggy']} | {tr['Fail on Fixed']} |\n"
    )

md.append("\n## Interpretation\n")
md.append(
    "A generated test is counted as a valid regression test only when the same test "
    "fails on the buggy checkout and passes on the fixed checkout after applying the official patch. "
    "Cases without generated tests or without required repository metadata were not counted as successful. "
    "Tests that failed on both buggy and fixed versions were treated as invalid because they do not isolate the target bug.\n"
)

OUT_MD.write_text("".join(md), encoding="utf-8")

print("[WROTE]", OUT_MD)
print("[WROTE]", OUT_CSV)
print()
print("Valid:", valid)
print("Generated:", generated)
print("Ready:", ready)
print("Skipped:", skipped)
