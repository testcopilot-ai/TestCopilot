# Reviewer 2, Comment 7 — repair-loop temperature × repair-budget experiment

This new prospective experiment reruns only TestCopilot's validation-and-repair
loop on fixed pre-repair inputs from the strictly isolated prior experiments.
It does not reconstruct the original historical Table XII or regenerate
initial candidates, context, or scenarios.

## Nine crossed configurations
| Temperature setting | T | Fixed max_tokens per LLM request | Maximum repairs |
|---|---:|---:|---|
| Normal | 0 | 800 | 1, 2, 3 |
| Standard | 1 | 800 | 1, 2, 3 |
| Stochastic | 2 | 800 | 1, 2, 3 |

Fixed model: deepseek-flash via API, thinking disabled. All requests within
the repair loop (validation and repair) use the assigned temperature and
common explicit token cap. The cap of 800 was chosen prospectively, not
recovered from historical runs. Actual token consumption and request counts
are recorded. Normal, Standard and Stochastic are labels, not guarantees of
determinism or a statement about model internals.

Exactly 50 task IDs per dataset are sampled with seed 42 from the full prior
rosters (164 HumanEval, 151 MBPP, 210 LeetCode), regardless of previous results.
Unavailable upstream inputs remain assigned and are not replaced. This is
150 tasks, nine conditions, 1,350 task-condition outcomes. Randomized ordering
of 450 task-temperature trajectories is frozen before new calls.

### Compute-aware paired repair caps
For each task and temperature, generate one trajectory with a maximum of
three repairs. At each completed repair that still fails static/semantic
validation, save exactly the outcome a loop capped at that repair count
would return (discarded). A successful validation terminates the trajectory
and the retained test is preserved for every larger cap. An error terminates
the still-active conditions; earlier completed cap outcomes are unchanged.
The maximum cap never enters model calls: the repair prompt contains only the
current iteration number and permitted diagnostics. Thus the cap-1 and cap-2
observations are shared prefixes of the cap-3 run, not independent stochastic
replicates. No future feedback or final execution result determines a
checkpoint. This enables like-for-like comparisons without spending for
separate duplicate prefixes. Compare temperatures at fixed repair cap and
repair caps at fixed temperature. Do not compare only the diagonal, which
would confound temperature and repair budget.

Worst-case new logical calls: 450 × (4 validation + 3 repair) = 3,150.
Actual count can be lower due to missing input, static failure, early pass,
or model error. One realization per task/temperature; not a repeated-run
variance study. Request acceptance and reported model are logged, not
independent verification of the provider's hidden decoding internals.

## Server instructions
Required prior artifacts in each of:
- reviewer2_isolation_humaneval_164
- reviewer2_isolation_mbpp_151
- reviewer2_isolation_210

Files: tasks.jsonl, nonoracle/all_tasks.jsonl,
nonoracle/generation_frozen.json, pool/references.jsonl,
pool/heldout_mutants.jsonl.

Run from your existing project:
```bash
cd ~/ScenarioGenerated
conda activate furqan_env
unzip Reviewer2_Concern7_Repair_Loop_3x3.zip
# Install only missing dependencies if needed.
python -m pip install numpy pandas scipy pytest sortedcontainers

# Prepare and verify all full rosters/freeze/pool identities, then sample.
# No model calls or generated-code execution.
python Reviewer2_Concern7_Repair_Loop_3x3/run_controlled.py \
  --phase prepare --limit-per-dataset 50 --out reviewer2_repair_loop_3x3_150

# Verify pytest runner with a known synthetic reference and mutant.
python Reviewer2_Concern7_Repair_Loop_3x3/run_controlled.py --phase smoke-test
```
Review input_accounting.csv before authorizing API use. Stop if input identity
or smoke check fails; do not substitute unverified data. Configure existing
DEEPSEEK_API_KEY privately in the environment (never in code/GitHub).

```bash
python -u Reviewer2_Concern7_Repair_Loop_3x3/run_controlled.py \
  --phase generate --out reviewer2_repair_loop_3x3_150 --allow-model-calls \
  2>&1 | tee reviewer2_repair_loop_3x3_150/generation_console.log
```
The same command resumes saved request/trajectory checkpoints. No selective
retries after completed model errors; authorization, quota or invalid
parameter errors stop the run. The three budget snapshots for every
trajectory are frozen before offline evaluation.

Generated tests and implementations are executable Python; use a disposable,
unprivileged network-restricted environment with no sensitive files, API keys
or privileged mounts. Subprocess timeouts and limits are not a full security
sandbox. Provide the package and frozen output directory to that environment.
Then:
```bash
env -u DEEPSEEK_API_KEY -u OPENAI_API_KEY python -u \
  Reviewer2_Concern7_Repair_Loop_3x3/run_controlled.py \
  --phase evaluate --out reviewer2_repair_loop_3x3_150 \
  --allow-test-execution --jobs 4
```
Offline evaluation resumes checkpoints. Identical retained test source for
the same task and unchanged reference/mutant pool reuses its exact recorded
execution outcome across settings (execution_reused_from identifies this).
No model calls in evaluation. Regenerate statistics without execution:
```bash
python Reviewer2_Concern7_Repair_Loop_3x3/run_controlled.py \
  --phase summarize --out reviewer2_repair_loop_3x3_150
```

## Results
- repair_loop_summary.csv: 27 rows (3 datasets × 3 temperatures × 3 caps),
  assigned tasks, retained tests and retention rate, initial passes, repair
  triggers, repaired successes, first acceptance at each cap, reference-pass
  counts, defined MS counts, mean MS (%), all-assigned fault-detection yield,
  actual repair/validation call counts and reported tokens.
- configuration_summary.csv: additionally sample SD, mutant-level counts,
  undefined cases, token allocations and model errors.
- per_task_ms.csv, mutant_outcomes.csv, case_outcomes.csv: actual offline
  outcomes, not LLM judgment-derived mutation scores.
- paired_statistics.csv: 54 planned comparisons per endpoint, temperature
  comparisons at fixed cap and cap comparisons at fixed temperature;
  common-defined paired MS, Wilcoxon, marginal Vargha–Delaney A12, paired
  percentile bootstrap intervals; exact McNemar for the all-assigned
  observed-detection yield; Holm adjusted across all 54 comparisons per endpoint.
- table_xii_controlled.tex, table_xii_pairwise.tex: LaTeX derived from runs.
- manifest.json, input_accounting.csv, generation/, frozen_final_tests.jsonl:
  sample identity, freeze and actual request/response evidence.
- call_accounting.csv: each cap's prefix call/token consumption; overlapping
  prefixes must NOT be summed to claim total billed tokens.
- trajectory_call_accounting.csv: unique max-3 trajectory consumption,
  counted once per task/temperature. API retries/interrupted network calls
  can involve additional charges; observed attempt logs are preserved.
- analysis_notes.json: model identity and statistical/reporting limits.

MS is conditional on all reference tests passing, exercising the target, and
a nonempty attempted mutant pool; inconclusive attempted mutants remain in
the denominator. Undefined scores are excluded from conditional means, not
imputed. The all-assigned yield counts a task as observed success iff the
retained suite passes on the reference and kills at least one held-out mutant.
A non-success is not necessarily a confirmed execution failure. No manual
equivalence exclusion; empty and unavailable comparisons stay visible.
The newly accepted count is acceptance after exactly cap repairs, not all
retained tests. Repair success rate among triggered tasks is descriptive.
FAR is not evaluated (mutants are not executed for reference-ineligible suites).
No baseline comparisons or historical recomputation are claimed. Fixed M
isolates temperature and repair-budget effects from token-budget variation;
this does not quantify the effect of changing M. No equivalence claim follows
from nonsignificant p-values.

## Validation of this archive
Synthetic workflow test verified that R=1 is discarded, R=2 succeeds and R=3
preserves the same candidate, and that prefixes use 3, 5, 5 logical requests
rather than independently rerunning the calls. Synthetic literal subprocess
mutant execution also passed. Local pytest dependency was absent, so the
actual pytest smoke test was skipped and must be run on the server. No real
benchmark tasks or paid API requests were executed when building this archive.
