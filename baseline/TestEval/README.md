# TestCopilot Experiments

Research scripts for Zero-Shot, scenario-based, and agent-assisted Python unit-test generation and evaluation on **HumanEval, MBPP, and LeetCode**.

## Important provenance note

The original Zero-Shot generator source was not present among the recovered uploads.  
`scripts/common/generate_zeroshot_tests.py` is therefore a **reconstructed implementation** of the documented Zero-Shot protocol, not a byte-for-byte recovery of the deleted script.

The reconstructed generator creates initial tests from **only**:
1. the natural-language functional requirement; and
2. the canonical function/method signature.

It does not include scenarios, ranked examples, reference implementation bodies, mutant code, hidden tests, coverage results, or execution feedback in the LLM prompt. By default, it requests 14 independent pytest test functions per task.

## Repository layout

```text
TestCopilot-Experiments/
├── scripts/
│   ├── common/
│   │   └── generate_zeroshot_tests.py
│   └── leetcode/
│       ├── generate_scenario_tests.py
│       ├── compute_scenario_metrics.py
│       ├── evaluate_final_metrics.py
│       └── run_agent_evaluation.py
├── data/
│   └── README.md
├── outputs/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 1. Environment setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Linux/macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set your API key in `.env`. Never commit `.env`.

## 2. Zero-Shot generation for all three datasets

The same generator supports CSV, XLSX, JSON, and JSONL inputs. Run it once per dataset.

### HumanEval

For the standard HumanEval JSONL format, `prompt` contains the function stub and docstring, and `task_id` identifies the task:

```bash
python scripts/common/generate_zeroshot_tests.py \
  --dataset humaneval \
  --input data/humaneval/HumanEval.jsonl \
  --id-col task_id \
  --requirement-col prompt \
  --signature-col auto \
  --output outputs/zeroshot/humaneval_zeroshot_tests.csv
```

The generator extracts the docstring as the requirement and the function header as the signature. It does not send the implementation body to the model.

### MBPP

For the standard MBPP JSONL format, `text` is the natural-language task description. The `code` field is used locally only to extract the function signature if a signature column is absent; the code body is not sent to the LLM:

```bash
python scripts/common/generate_zeroshot_tests.py \
  --dataset mbpp \
  --input data/mbpp/mbpp.jsonl \
  --id-col task_id \
  --requirement-col text \
  --signature-col auto \
  --signature-source-col code \
  --output outputs/zeroshot/mbpp_zeroshot_tests.csv
```

### LeetCode

For the LeetCode CSV/XLSX containing functional requirements and method signatures:

```bash
python scripts/common/generate_zeroshot_tests.py \
  --dataset leetcode \
  --input data/leetcode/leetcode_tasks.csv \
  --id-col Dataset_ID \
  --requirement-col Functional_Requirement \
  --signature-col Method_Signature \
  --output outputs/zeroshot/leetcode_zeroshot_tests.csv
```

If your column names differ, replace the column arguments with the exact names in your file. The generator also attempts common column-name aliases when a column argument is `auto`.

### Check the input mapping before making API calls

```bash
python scripts/common/generate_zeroshot_tests.py \
  --dataset humaneval \
  --input data/humaneval/HumanEval.jsonl \
  --dry-run
```

### Useful options

- `--tests-per-task 14`: number of requested test functions (default: 14).
- `--temperature 0.2`: generation temperature (default: 0.2).
- `--limit 50`: process only the first 50 rows in the selected range.
- `--start 100`: start from row index 100.
- `--resume`: skip task IDs already saved with `Status=generated`.
- `--provider deepseek` or `--provider openai`: choose an OpenAI-compatible API provider.
- `--model MODEL_NAME`: override the model configured in `.env`.

The output CSV includes the dataset/task ID, functional requirement, method signature, generated pytest code, number of generated test functions, status, and any error message.

## 3. LeetCode scenario-based generation

This is the existing scenario-generation script. Unlike Zero-Shot, it consumes a ranked initial test example as a few-shot/contextual input.

Expected input columns:
- `Dataset_ID`
- `Functional_Requirement`
- `Method_Signature`
- `Ranked_Test_Case`
- `Correct_Code` or `Code` (used by the script for local context/helper extraction)

```bash
python scripts/leetcode/generate_scenario_tests.py \
  --input_csv data/leetcode/zeroshot_leetcode_detailed_results.csv \
  --output_csv outputs/leetcode/leetcode_scenario_generated_testcases.csv
```

The scenario-generation script expects a **ranked/enriched input table** containing `Ranked_Test_Case` and `Correct_Code` or `Code`. The standalone Zero-Shot output is not automatically ranked and does not contain the reference-code column; it must first be combined with the separately produced ranking/reference metadata using your existing ranking workflow. This repository does not invent or replace that missing ranking step.

The DeepSeek API key is read from the environment; it is no longer embedded in the source.

## 4. LeetCode scenario-generated metrics

```bash
python scripts/leetcode/compute_scenario_metrics.py \
  --input_csv outputs/leetcode/leetcode_scenario_generated_testcases.csv \
  --out_per_row outputs/leetcode/leetcode_scenario_metrics_per_row.csv \
  --out_summary outputs/leetcode/leetcode_scenario_metrics_summary.csv
```

This script uses the lightweight string-replacement mutation operator list defined in its source. It should not be described as a MutPy run.

## 5. LeetCode final metrics

```bash
python scripts/leetcode/evaluate_final_metrics.py \
  --input-csv data/leetcode/leetcode_deepseek_scenario_refined_tests.csv \
  --output-csv outputs/leetcode/leetcode_scenario_final_evaluation_metrics.csv \
  --timeout 5
```

This script uses its own AST-based mutation visitor. It is a separate implementation from the lightweight string-replacement mutation routine in `compute_scenario_metrics.py`.

## 6. LeetCode agent evaluation

```bash
python scripts/leetcode/run_agent_evaluation.py \
  --input_csv data/leetcode/leetcode_scenario_generated_testcases.csv \
  --out_per_row outputs/leetcode/agent_per_row.csv \
  --out_summary outputs/leetcode/agent_summary.csv
```

This is an LLM-assisted agent evaluation/repair script. It is not a substitute for executing the generated tests against a reference implementation and mutants.

## 7. Mutation-analysis and interpretation notes

The two LeetCode metric scripts implement different lightweight mutation mechanisms:
- `compute_scenario_metrics.py`: textual operator substitutions.
- `evaluate_final_metrics.py`: AST-based mutation visitor.

Neither script, by itself, implements the paper's full manual equivalent-mutant adjudication protocol or produces a complete generated/invalid/equivalent/retained/killed mutant audit trail. Do not label these scripts as a reproduction of a MutPy-based experiment unless the actual MutPy workflow and its artifacts are separately supplied.

Some coverage fields in `evaluate_final_metrics.py` are explicitly approximated in the original implementation (for example, branch coverage is assigned from statement coverage, and path coverage is derived heuristically). Do not report those proxy fields as independently measured branch/path coverage without revising and validating the implementation.

## 8. Data and GitHub hygiene

Place local benchmark files under `data/`. The repository `.gitignore` excludes datasets, generated CSV/XLSX files, logs, virtual environments, and `.env` by default. Add benchmark data only if its license permits redistribution.

The API credentials found in the uploaded source files have been removed from the repository copies. Because a credential was exposed in source code, revoke/rotate it at the provider and use the new value in your local `.env`.

## 9. Reproducibility

Record the following for each run:
- dataset version and input-file checksum;
- provider, model, temperature, token limit, and generation date;
- requested and actual test-function counts;
- script commit hash;
- per-task generation status and errors.

The generated output CSVs are local experiment artifacts and are intentionally not committed by default.


## 10. Push to GitHub

Create an empty repository on GitHub, then run these commands from the project folder:

```bash
git init
git add .
git commit -m "Prepare TestCopilot experimental scripts"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace the remote URL with your actual GitHub repository URL. Check `git status` and `git diff --cached` before committing to confirm that no dataset, generated result, `.env`, or private credential is staged.
