# Reconstructed selection accounting (16 December 2026)

This additive audit reconciles the archived membership snapshots and preflight records. The original LOCAL roster contains 50 unique IDs across 12 repositories. Both LOCAL_ENRICHED snapshots retain exactly these 50 IDs; only 37 have base revision and developer patch metadata. The historical preflight records 13 missing-base-commit cases, 29 wrong-HEAD cases and eight ready cases. These are validation-readiness statuses, **not sequential sampling exclusions**. The alternate COMPLETE roster has 37 shared IDs and 13 different IDs on each side; its place in the chronology and reasons for the differences are not established. Do not present it as a documented selection step.

The final TestCopilot roster retains 47 initial IDs and adds three previously validated Django tasks in place of three unsuccessful Astropy tasks. This is outcome-dependent. The initial strict-success count is 17/50 by reconstruction; the final count is 20/50. The final cohort includes four no-artifact tasks and nine generated-but-unexecuted tasks. The 37 attempts include two collection/environment errors. All 50 remain in the denominator for cohort-level accounting.

The recovered candidate-pool transcript reports 41,283 local file entries, 3,344 unique identifiers and 1,626 unidentified repository labels. The 1,718 identifiable and 1,668 not-selected counts are arithmetic. The scan includes overlapping roots and arbitrary local metadata files; neither a duplicate-instance exclusion count nor complete official SWE-bench membership is recoverable from these aggregates. No per-candidate feasibility exclusion count is invented. Initial sampling is recorded as preceding validation, but the final sample is outcome-dependent and may favor function-level compatibility.

Files:
- `selection_stage_accounting.csv`: available stage counts, evidence and interpretation.
- `task_membership_and_preflight_ledger.csv`: 66 distinct task identifiers from the archived rosters and baseline, with preflight states and final historical TestCopilot outcomes.
- `selection_source_manifest.json`: exact GitHub source paths and blob hashes.

This is a retrospective reconstruction, not a replacement for the missing contemporaneous full candidate ledger. Existing archived files should remain unchanged.
