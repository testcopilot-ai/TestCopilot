# Final 50-task adapted AutoCodeRover comparison (18 December 2026)

This is the latest observed suite-level comparison on the final **curated** TestCopilot cohort of 50 identical task IDs (48 SWE-bench instances and two historical Django tickets). It supersedes the earlier retrospective paired pilot for this particular endpoint, not the historical records themselves. The previous reported ACR 17/50 could not be substantiated and is not used here. The ACR configuration is a test-generation adaptation, not a claim about full AutoCodeRover repair capabilities. Equal task membership does not establish identical historical information access, model budgets, or execution environments.

## Results

| Metric | TestCopilot (archived) | Adapted AutoCodeRover (final recovery) |
|---|---:|---:|
| Cohort | 50 | 50 |
| Generated suites/artifacts | 46 | 50 |
| Observed strict regression suites | 20 | 2 |
| Observed strict success / full cohort | 40% | 4% |

ACR: 13 invalid-syntax suites; 2 collection failures (recorded PARTIAL_OR_UNRESOLVED); 1 no-tests-collected; 32 no strict regression; 2 strict execution candidates supported by archived issue/test/patch and execution evidence. There are 477 individual fail-to-pass candidates across 24 tasks; they are not 477 independently validated regressions or 24 successful complete suites. No recorded UNRESOLVED_SETUP status remains.

The observed endpoint is a documented strict regression suite per assigned task, with all other outcomes classified as no observed success. Non-execution is not evidence of actual test failure. On the full cohort: both succeed 2; TestCopilot only 18; ACR only 0; neither observed success 30. Difference 36 percentage points; exact two-sided McNemar p = 0.00000762939453125; task-pair bootstrap 95% CI [22, 50] percentage points (10,000 resamples, seed 42).

Sensitivity: require TestCopilot's archived buggy and fixed statuses to be explicit PASS/FAIL (not environment/collection error or NOT_RUN), and ACR's outcome to be STRICT_EXECUTION_CANDIDATE or NO_STRICT_REGRESSION with nonempty buggy/fixed execution counts and no error or skipped entries. This yields 24 pairs: both succeed 2; TestCopilot only 14; ACR only 0; neither 8. TestCopilot 16/24, ACR 2/24, difference 58.33 percentage points, exact p = 0.0001220703125, bootstrap 95% CI [37.5, 75] pp. This subset is selected by execution availability and is not an independent sample.

## Evidence and reproducibility

- `paired_task_level_results.csv` — all 50 matched outcomes; execution-status subset flag.
- `statistical_summary.json` and `calculate_paired_statistics.py` — exact McNemar and paired bootstrap; run `python calculate_paired_statistics.py` with NumPy installed. No LLM or test execution required.
- `testcopilot_archived_task_results.csv` — existing classifications; original repository's selection CSV is unchanged.
- `AutoCodeRover_FINAL_50_summary.csv`, `fresh_task_results.json`, `summary.json` — final ACR results.
- `ACR_FINAL_VERIFICATION.zip` — source/patch/test and archived execution evidence for the two strict ACR candidates, plus full-cohort summaries.
- `strict_candidate_evidence_review.json` — hash, JUnit/JSON, and execution-ID checks for SymPy-21379 (11 fail-to-pass, 20 fixed passes) and Seaborn-3407 (16 fail-to-pass, 19 fixed passes). Failures concern the reported PolynomialError and MultiIndex KeyError, respectively. Several assertions are weak, so this is defect-reproduction evidence, not comprehensive test quality verification.
- `experiment_configuration.json` is the historical initial snapshot; see `recovery_configuration_addendum.md` for later changes.

## Interpretation limits

The archived TestCopilot records report 20 valid suites; all 20 have FAIL_ON_BUGGY/PASS_ON_FIXED classifications, but the raw logs for all 20 were not independently audited here. The shared intended endpoint is defect-revealing buggy behavior and a passing fixed suite, not necessarily identical harness-level error classification. The three Django replacement cases were documented as paired executions; a defect-revealing runtime exception can count in TestCopilot's archived results. ACR strict classification uses pytest failure entries, matching test IDs, all fixed tests passing, and no errors or skips. Avoid asserting identical harness criteria beyond the documented common endpoint. Neither the full-cohort p-value nor the complete-status sensitivity result establishes unbiased superiority on SWE-bench: three outcome-dependent replacements, historical configuration differences, missing TestCopilot executions, and repository clustering remain limitations. Zero-shot historical results are not incorporated into this matched comparison.
