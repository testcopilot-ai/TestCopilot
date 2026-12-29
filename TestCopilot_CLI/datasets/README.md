# TestCopilot benchmark inputs

Prepared for the existing TestCopilot CLI (v0.1.0). The files contain the saved
function-level benchmark cohort of 525 tasks: HumanEval (164), MBPP (151),
and LeetCode (210). They are not newly generated test cases or execution results.

## Contents
Each of HumanEval/, MBPP/, LeetCode/, all/ and smoke/ contains:
- tasks.jsonl: Dataset_ID, Dataset, Functional_Requirement, Method_Signature.
  Only requirements and declarations are projected to the model.
- references.jsonl: Dataset_ID, Dataset, reference, reference_sha256.
  Complete offline reference modules, for automated ranking (if explicitly
  enabled) or evaluation only. Do not pass them as generation task inputs.

all/ contains all 525 records. smoke/ contains HumanEval/1, Mbpp/8 and
LeetCode task 1462 (one per dataset). The stable IDs are preserved:
HumanEval/N, Mbpp/N, and the original numeric-string LeetCode problem ID.
The original archive and CSV source hashes, target and signature provenance,
and notable adjustments are recorded in dataset_summary.json and manifest.csv.

## Install the dataset package
Upload this ZIP to the installed CLI directory and extract in that directory.
Check there is no existing datasets/ directory with files you need to preserve.

```bash
cd ~/ScenarioGenerated/Cli/TestCopilot_CLI
unzip TestCopilot_CLI_Datasets.zip
conda activate furqan_env
```

Check the dataset files without making model calls or running reference code:
```bash
testcopilot prepare --input datasets/all/tasks.jsonl \
  --out "runs/datasets_check_$(date +%Y%m%d_%H%M%S)"
```

## Run all stages on a small three-dataset sample
This assumes your existing configs/deepseek_flash_offline.json and previously
working local/offline context-model configuration. A valid API key is still
required for the LLM stages. Do not put API keys inside configuration files.
```bash
DATA=datasets/smoke
STAMP=$(date +%Y%m%d_%H%M%S)
RUN="runs/smoke_generation_$STAMP"
MUT="runs/smoke_mutants_$STAMP"
MET="runs/smoke_metrics_$STAMP"

HF_HUB_OFFLINE=1 testcopilot run \
  --input "$DATA/tasks.jsonl" \
  --config configs/deepseek_flash_offline.json \
  --out "$RUN" \
  --allow-model-calls
```

The default CLI ranking is non-oracle ranking, not a reconstruction of the
historical paper's oracle-informed ranking. Using a different ranking protocol
requires its documented configuration and corresponding ranking inputs.

## Offline mutant generation and evaluation
Only execute generated tests in a disposable network-isolated environment
without secrets or valuable files. TestCopilot process isolation is not a
security sandbox. Install the evaluation requirements (pytest, coverage,
sortedcontainers; the legacy metrics runner additionally uses radon and pandas).

```bash
testcopilot mutate \
  --references "$DATA/references.jsonl" \
  --out "$MUT"

testcopilot evaluate \
  --input "$RUN/validation_results.jsonl" \
  --references "$DATA/references.jsonl" \
  --evaluation-mutants "$MUT/evaluation_mutants.jsonl" \
  --out "$MET" \
  --coverage --jobs 1 --exec-timeout 30 \
  --accept-execution-risk

cat "$MET/per_task.csv"
cat "$MET/summary_by_dataset.csv"
cat "$MET/summary.json"
```

Omitting --cap selects each dataset's CLI default retained mutant upper bound
(15 for HE/MBPP, 40 for LeetCode), not a guaranteed mutant count. MS, FAR,
statement and branch coverage, per-case results and mutant/operator accounting
are the integrated evaluator's outputs. Other legacy metrics use the separately
documented upstream runner and its definitions.

## Full benchmark runs
Set DATA to datasets/HumanEval, datasets/MBPP, datasets/LeetCode or datasets/all
before repeating the generation and evaluation commands, using a fresh STAMP
and new RUN, MUT, MET paths each time. A full run makes many paid model calls.
Use --limit 2 for a quick check on a single dataset, or use smoke/ to check all
three in one run. Keep the reference manifest separate from model prompts.

## Provenance and validation
- Membership comes from the supplied RQ5_Reference_Datasets.zip, which contains
  the saved 164 HumanEval, 151 MBPP and 210 LeetCode source records. The broader
  original MBPP CSV contains 399 rows; only the 151 saved-cohort IDs are included.
- HumanEval and MBPP requirement text (trimmed at the edges) and reference bodies
  are from the original supplied CSVs. For Mbpp/260, the CSV preserves the
  correct encoding of the task name; the archived schema contained mojibake.
- HumanEval signatures are the original valid declarations. For 54 MBPP records
  whose original signature cells contained implementation text or invalid
  declarations, the declaration only was recovered from the reference AST.
- LeetCode requirements, source and intended method names come from
  leetcode-py-all.jsonl. All 210 IDs and reference sources matched the supplied
  historical Temp_0 CSV. Where its Method_Inferred field disagreed with the
  archived func_name (34 tasks), the archived target's actual AST declaration
  was used, not the historically inferred __init__.
- All 525 task records passed the CLI's input parser without content changes,
  all signatures matched their declared target and parameter structure,
  all references passed Python compilation, and reference hashes/IDs aligned.
  References were not executed, so runtime dependencies and semantic
  correctness are not independently certified. No generated tests, old metrics,
  or equivalent-mutant judgments are included or fabricated.

These inputs enable a new CLI experiment; they do not reproduce historical
metrics or certify equivalent model, ranking, or execution configurations.
