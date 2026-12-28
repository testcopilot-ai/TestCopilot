# Reviewer 2 — Comment 8: matched-allocated-budget component ablation

This is a new, paired supplementary study. It does not replace the historical
results or the 525-task information-isolation study. The latter controls the
selection of the representative initial test, not individual downstream modules.

## Server commands

Extract this archive in `~/ScenarioGenerated`, alongside the completed
`reviewer2_isolation_humaneval_164`, `reviewer2_isolation_mbpp_151`, and
`reviewer2_isolation_210` output directories from the earlier experiment.
Keep the existing `DEEPSEEK_API_KEY` environment variable. Use the existing
Python environment with pytest, coverage and sortedcontainers.

```bash
cd ~/ScenarioGenerated
unzip Reviewer2_Component_Ablation.zip
python Reviewer2_Component_Ablation/run_component_ablation.py --check-only
python -u Reviewer2_Component_Ablation/run_component_ablation.py \
  --dataset all --limit 50 --model deepseek-flash --temperature 0 \
  --max-tokens 4096 --jobs 4 --exec-timeout 5 \
  2>&1 | tee component_ablation_150.log
```

The first command that runs the script makes no API requests and performs no
test execution. It checks the full prior roster, samples 50 IDs without
replacement (seed 42) from each dataset, checks the selected source hashes,
shared initial and context checkpoints, first-static candidate selection and
held-out pool identities/disjointness. It reports empty mutant pools and
unavailable shared inputs *without replacing these tasks*. Paths can be
overridden using `--humaneval-source`, `--mbpp-source`, and
`--leetcode-source`.

If interrupted, repeat exactly the run command with `--resume`. The script
also accepts `--dataset HumanEval`, `--dataset MBPP` or `--dataset LeetCode`
to run one dataset at a time. Do not run concurrent processes writing to
the same output directory. Use a fresh `--out` if changing experimental
settings. For a smoke run with real API calls, use a separate output, e.g.
`--dataset HumanEval --limit 1 --out ablation_smoke`; it is not part of the
150-task analysis. See local mock tests below for a no-API test.

## Design and budgets

Sample the whole original rosters before inspecting any new performance.
Do not replace missing outcomes. Reuse the earlier strictly non-oracle
representative test and synthesized context as shared, fixed inputs. The
initial candidate pool and context computation are **not repeated**.
No execution outcomes, ranking scores, reference bodies or mutant sources
are passed to model prompts. Context is a heuristic, not an oracle.

Fresh downstream calls use a common model, temperature, cap of 4096
completion tokens per request (configurable), requested 14 behavioral checks
(configurable), one final suite, and the same static checker and held-out
evaluation harness. There are four paired contrasts:

| Contrast | Arm A | Arm B | New calls per task, including shared stages used by both |
|---|---|---|---|
| Scenario representation | Abstract scenario plan → executable suite | Executable draft → finalized executable suite | 2 vs 2 |
| Context information | Scenario plan and suite receive synthesized cues | Same two stages receive empty cues | 2 vs 2 |
| Retention gate | Same scenario suite, use V1–V7 verdict and static check | Same suite, compute but mask verdict; static check only | 3 vs 3 (two generation calls + shared validation) |
| Diagnostic feedback | Same scenario suite, revise with static/V1–V7 feedback, final static/V1–V7 gate | Revise blindly, same final gate | 5 vs 5 (two generation calls + shared validation + one revision + final validation) |

The scenario contrast specifically controls for a second LLM generation call:
both arms produce one final suite and one intermediate artifact. The direct
arm's intermediate artifact is code, so counts of *code* candidates differ
by construction; no intermediate is executed or ranked. Both arms request
14 distinct checks, but realized pytest case counts need not be identical.
The context experiment tests the value of receiving the already synthesized
cues, **not** an end-to-end runtime saving from skipping synthesis.

For diagnostic feedback, both arms share the original validator output as
a computation; only the feedback-informed arm sees that output. We use one
fixed revision opportunity even if the initial suite passes, then the same
final gate. This is not the historical adaptive up-to-three-repair pipeline.
The validator is also asked to inspect safe-but-static-invalid candidates
in this fixed-budget experiment, while the static gate still disqualifies
them from execution. If an earlier shared input or valid common validation
response is absent, dependent conditions are missing; never generate
replacement tasks or selectively retry because of results.

Only eleven distinct scheduled downstream stages per task are needed:
six generation calls, one shared initial validator, two revision calls and
two final validators. Thus the maximum scheduled new requests is 1,650
for all 150 tasks. Identical request bodies reuse cached responses (including
across the two final validators if the revised test is identical). Actual
calls can be lower; interrupted and fatal attempts may incur charges not
recorded in reported usage. Input tokens naturally differ with scenario,
draft and diagnostic contents; the allocated completion ceilings and planned
call counts are matched, **not actual total token consumption**. The output
reports logical usage for each arm, actual unique cached API requests, known
reported token usage, stage-level candidate counts, partial completion and
the inherited shared-work accounting. Shared historical usage is reported as
unique recorded completed request usage, not a reconstructed invoice.

## Output and interpretation

For all three datasets, the script freezes all new suites and prompt traces
before offline evaluation. References and the same held-out mutants as the
prior isolation experiment are used only in offline evaluation. Identical
final suites for the same task share execution records, reducing repeated
pytest executions without creating extra selection opportunities. Execution
uses the previous pytest metric protocol: MS is defined only for a
reference-passing suite with at least one retained mutant; inconclusive
eligible runs are included in the attempted denominator, with resolved
scores separately reported. FAR uses unique mutant-failing test IDs with
paired reference outcomes. Coverage is recorded using the previous worker.
Rejected suites do not undergo offline execution; their task IDs remain in
all assigned denominators. Report undefined metrics alongside task retention
and the conservative all-task rate of suites that pass the reference and kill
at least one held-out mutant. A reference-pass condition alone does not
establish semantic correctness. Per-pair bootstrap CIs use 10,000 resamples
with seed 42; both common-defined and complete-logical-budget subsets are
reported. No causal conclusion should be based on conditional means from
different task subsets.

Do not interpret the matched allocated budgets as exact equal realized
tokens, identical candidate types, or proof of independence from model
pretraining. The original stage ablation (Initial Test vs Scenario-Based
Test vs full TestCopilot) should be described as a pipeline-stage comparison;
historical call/token budgets must come from actual archived records, not
from this experiment. These controls support more precise component-level
interpretation without reconstructing historical traces.

```bash
cat reviewer2_component_ablation_150/all_datasets_comparison.csv
cat reviewer2_component_ablation_150/all_datasets_summary.json
cat reviewer2_component_ablation_150/HumanEval/budget_summary.csv
cat reviewer2_component_ablation_150/MBPP/api_usage.json
cat reviewer2_component_ablation_150/LeetCode/comparison_summary.json
```

Each dataset also contains selected task IDs, protocol and hash manifests,
shared-work usage, raw model stage records (no API keys), prompt audit,
frozen test sources, raw reference/mutant/test-case outcomes, and paired
task contrasts. Generated Python is untrusted; the evaluator strips API keys
and uses temporary directories, but is not a security sandbox. Run on an
isolated account/container without sensitive credentials or unrelated files
accessible to the evaluator. The check-only mode does not run generated code.

## Local tests (no API calls)

```bash
cd Reviewer2_Component_Ablation
python -m unittest discover -s tests -v
```
