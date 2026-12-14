# Candidate-pool and cohort accounting

## Initial sampling

The recovered June 16, 2026 terminal transcript for `select_swebench_real_project_sample_LOCAL.py` reported:

```text
[INFO] candidate metadata files found: 41283
[INFO] unique instances found: 3344
unknown: 1626
```

These are recovered transcript excerpts, not a newly executed selector or a complete original selection log. The selector used seed 42 and repository-balanced sampling. The initial sample contained 50 tasks across 12 repositories. The 1,718 identifiable IDs are calculated as 3,344 minus 1,626; 1,668 is the arithmetic difference between the identifiable IDs and the initial sample size, not a verified count of individually screened exclusions. The original per-candidate exclusion ledger and complete candidate-pool membership are unavailable. The initial sampling preceded validation according to the recorded procedure; the final cohort did not remain outcome-independent. Repository availability, dependency compatibility and execution feasibility were assessed during validation.

| Accounting item | Count |
|---|---:|
| Local candidate metadata files | 41,283 |
| Unique instance IDs | 3,344 |
| Unidentified repository labels | 1,626 |
| Identifiable repository labels (derived) | 1,718 |
| Initial sampled tasks | 50 |
| Identifiable IDs minus sampled count (derived, not an exclusion ledger) | 1,668 |

## Cohort changes and final outcomes

Three unsuccessful Astropy tasks were removed after validation and three previously validated Django tasks were added. The following are the removed and added sets; no one-to-one replacement mapping is asserted.

| Removed task ID | Added task ID |
|---|---|
| `astropy__astropy-13033` | `django_32332` |
| `astropy__astropy-13438` | `django_32347` |
| `astropy__astropy-14379` | `django__django-11133` |

The rows above enumerate the two sets independently. The retained tasks contribute 17 strict valid regression suites; adding the three successful replacements yields 20/50 (40%). The implied pre-replacement count is 17/50 (34%), derived from the retained successes and the three unsuccessful removed tasks, not a new rerun. The final cohort consists of 48 SWE-bench instances and two historical Django tickets.

Four additional API-401 cases are documented as non-cohort tasks in the published final summary, not as sequential exclusions from the 50-task final cohort:

- `django__django-11239`
- `mwaskom__seaborn-3276`
- `psf__requests-2678`
- `sympy__sympy-12472`

The final 50 tasks have 20 strict valid regressions, 17 evaluated non-valid suites, nine generated but unexecuted suites (missing base revision or patch metadata), and four without generated artifacts. See [final task IDs](swebench_balanced_50_LOCAL.csv), [task-level results](final_replaced_50_validation_results.csv), and [final summary](final_replaced_50_validation_summary.json). The cohort CSV is a membership list, not a complete revision/issue metadata manifest.

## Retrospective baseline matching

The two historical 50-task cohorts share 43 task IDs. Seven are unique to each cohort. The seven AutoCodeRover-only IDs are the three removed Astropy and four API-401 cases above; the seven TestCopilot-only IDs are the three Django replacements and four PVLib tasks. Nine common IDs lack required base revision or patch metadata:

- `pydicom__pydicom-1139`
- `pydicom__pydicom-1256`
- `pydicom__pydicom-1413`
- `pydicom__pydicom-901`
- `pyvista__pyvista-4315`
- `sqlfluff__sqlfluff-1517`
- `sqlfluff__sqlfluff-1625`
- `sqlfluff__sqlfluff-1733`
- `sqlfluff__sqlfluff-1763`

The remaining 34 tasks are the paired replay targets. See [paired results](../baseline_comparison/paired_task_level_results.csv), [statistics](../baseline_comparison/statistical_summary.json), and [execution evidence](../baseline_comparison/paired_execution_evidence.zip). Only 13 pairs have determinate comparable outcomes; 21 remain unresolved. The original aggregate AutoCodeRover result of 17/50 could not be verified from archived execution records and is not used in the paired comparison.

## Archived selection script

The server-root copy of [the selection script](select_swebench_real_project_sample_LOCAL.py) is included without modification. SHA-256: `541a249b36ce88829a54b1d17b78e038d774bd10ba0eac29572dcf13a874f65a`. It was syntax-checked but not executed. Its presence does not reconstruct the missing historical per-candidate ledger or establish that this exact script revision produced the original sample.

Available replication-copy hashes (comparison only):

- `Real_project_validation/SWEbench_50_replication_v2/scripts/candidates/select_swebench_real_project_sample_LOCAL.py`: `541a249b36ce88829a54b1d17b78e038d774bd10ba0eac29572dcf13a874f65a` (identical).
- `Real_project_validation/SWEbench_50_replication_v2/scripts/workspace/select_swebench_real_project_sample_LOCAL.py`: `541a249b36ce88829a54b1d17b78e038d774bd10ba0eac29572dcf13a874f65a` (identical).
