# TestCopilot

**Replication package for the paper:** *Scenario-Driven Test Case Generation via a Structured LLM Pipeline*

![TestCopilot architecture](TestCopilet.png)

TestCopilot is a scenario-enriched, structured LLM pipeline for Python unit-test generation. It constructs behavioral scenarios from functional requirements and method signatures, instantiates executable pytest tests, and performs bounded validation and repair. Mutation analysis and coverage measurement are conducted offline.

The repository contains an installable command-line interface (CLI), benchmark inputs, original research scripts and supplementary evaluation artifacts. The CLI enables new, configurable experiments; it does not automatically reproduce the historical experimental results.

## Overview

- Requirement- and signature-driven initial test generation.
- Offline initial-test ranking and representative-test selection.
- Scenario Context Synthesis with Feedback (S-CGF), using LLM generation, lexical/semantic filtering, critic evaluation and NLI pruning.
- Scenario-driven executable pytest generation.
- Validation Module: computational static checks and LLM-based semantic assessment (V1–V7).
- Repair Module: bounded feedback-guided repair, with a maximum of three repair calls by default.
- Separate offline mutation analysis, false-alarm measurement and statement/branch coverage.
- Function-level evaluation and a separate real-project regression-testing workflow.

## Benchmarks

| Benchmark | Tasks | CLI input directory |
| --- | ---: | --- |
| HumanEval | 164 | `TestCopilot_CLI/datasets/HumanEval/` |
| MBPP | 151 | `TestCopilot_CLI/datasets/MBPP/` |
| LeetCode | 210 | `TestCopilot_CLI/datasets/LeetCode/` |
| **Total** | **525** | `TestCopilot_CLI/datasets/all/` |

The real-project evaluation contains a separate curated cohort of 50 historical defects (48 SWE-bench instances and two additional Django tickets). See [real-project replication artifacts](Real_project_validation/) for task identities, source revisions, test artifacts, selection records and paired baseline analyses.

### Reported historical benchmark results

The following are the results reported in the manuscript, not outputs of a new CLI run.

| Metric | HumanEval | MBPP | LeetCode |
| --- | ---: | ---: | ---: |
| Mutation Score (MS) | 99.3% | 99.3% | 84.4% |
| Reported overall coverage | 99.5% | 99.5% | 92.7% |
| Reported mutation-based faults detected | 179 | 157 | 178 |
| Reported false-alarm counts | 0 | 0 | 43 |
| Maintainability Index | 71.30 | 83.31 | 47.5 |

The reported aggregate MS of 94.33% is the unweighted mean of the three benchmark-level MS values. The function-level experiments use injected mutants, not historical software defects. Historical metrics and the CLI's supplementary evaluation protocol should not be treated as interchangeable. The mutation audit is retrospective and does not certify equality of all historical baseline mutant sets.

## Repository structure

```text
TestCopilot/
├── README.md
├── TestCopilet.png
├── TestCopilot_CLI/                 # Installable command-line interface
│   ├── pyproject.toml
│   ├── README.md
│   ├── configs/                    # Hosted/local models and role overrides
│   ├── datasets/                   # 525 task inputs and separate references
│   │   ├── HumanEval/
│   │   ├── MBPP/
│   │   ├── LeetCode/
│   │   ├── all/
│   │   ├── smoke/
│   │   └── README.md
│   ├── examples/                   # Synthetic demonstration inputs
│   ├── src/testcopilot/             # CLI and processing modules
│   ├── tests/
│   └── docs/
├── LLM-Based Evaluation/
│   ├── Mutation_Audit/
│   ├── Reviewer2_Concern7_Repair_Loop_3x3/
│   └── ...                         # Research scripts and result artifacts
├── Matched_Budget_Ablation/
├── Real_project_validation/
│   ├── tasks/                      # 50 final-cohort task folders
│   ├── selection/
│   ├── baseline_comparison/
│   ├── Zero_shot/
│   ├── AutoCodeRover/
│   ├── validation_evidence/
│   └── scripts/
├── baseline/
├── dataset/                        # Original research data
├── scenariogenerated/              # Original scenario-generation scripts
└── requirement.txt                # Legacy dependencies
```

## Command-line usage

All CLI commands below are run **from the `TestCopilot_CLI/` directory** unless otherwise indicated. Commands use Bash on Linux/macOS; Windows PowerShell installation and API setup are also shown. The examples use fresh output directories to avoid overwriting experiments.

For implementation details and limitations, see [CLI documentation](TestCopilot_CLI/README.md) and [implementation and provenance](TestCopilot_CLI/docs/IMPLEMENTATION.md).

## 1. Installation

Python 3.10 or higher. Linux is recommended for process timeouts, execution isolation, and local model inference.

Clone the repository and install the CLI:

```bash
git clone https://github.com/testcopilot-ai/TestCopilot.git
cd TestCopilot/TestCopilot_CLI
conda create -n testcopilot python=3.10 -y
conda activate testcopilot
python -m pip install --upgrade pip
python -m pip install -e '.[all]'
testcopilot --version
testcopilot --help
testcopilot doctor --config configs/gpt4_turbo.json
testcopilot self-test
```

If you already have the repository or your own Conda environment, enter its `TestCopilot_CLI` directory and activate your existing environment instead.

**Windows (PowerShell):**

```powershell
git clone https://github.com/testcopilot-ai/TestCopilot.git
Set-Location TestCopilot\TestCopilot_CLI
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[all]"
testcopilot --version
testcopilot doctor --config configs/gpt4_turbo.json
testcopilot self-test
```

Use an installed Python 3.10+ version if `py -3.10` is unavailable. Linux is recommended for full execution and local inference.

Minimal install (no API SDK or model download; command help, input preparation and standard-library tests):

```bash
python -m pip install -e .
testcopilot --help
```

Install only the features you need:

| Extra | Purpose |
|---|---|
| `[tables]` | CSV/XLSX mapping and repository mutation generator (pandas/openpyxl) |
| `[context]` | SentenceTransformer embeddings, Hugging Face transformers, DeBERTa NLI and PyTorch |
| `[evaluation]` | pytest, coverage.py, benchmark support (sortedcontainers), radon for legacy MI |
| `[realproject]` | requests for the original real-project generation scripts |

The vLLM inference server and GPU drivers are **not** installed by the CLI. Set them up separately if you use the local DeepSeek-Coder checkpoint. The dependency ranges are deployment ranges, not a claim that the original experiments used these exact versions. Record your environment with `python -m pip freeze > environment.txt` after installation.

## 2. First check — no paid API calls

```bash
testcopilot prepare --input examples/tasks.jsonl --out runs/prepared
testcopilot run --input examples/tasks.jsonl --config configs/gpt4_turbo.json \
  --out runs/dry_run --dry-run
```

Both commands only inspect and project task inputs. They do not connect to a model or execute a target.

To check all three supplied benchmark datasets together:

```bash
testcopilot prepare --input datasets/all/tasks.jsonl \
  --out "runs/datasets_check_$(date +%Y%m%d_%H%M%S)"
```

The dataset package includes separate `tasks.jsonl` and `references.jsonl` files. Reference implementations are offline inputs for automated ranking/evaluation only; never insert them into generation task inputs. Output directories must be new or empty: this avoids silently overwriting old experiments.

## 3. Model setup

**GPT-4 Turbo** (hosted):

```bash
read -rsp 'OpenAI API key: ' OPENAI_API_KEY; echo
export OPENAI_API_KEY
testcopilot doctor --config configs/gpt4_turbo.json
```

**DeepSeek-Coder-6.7B-Instruct** (local OpenAI-compatible vLLM endpoint; no hosted fallback):

```bash
# In a suitable GPU environment, install vLLM separately per its environment requirements.
# Start the server with the exact model identifier used by the CLI:
vllm serve deepseek-ai/deepseek-coder-6.7b-instruct --host 127.0.0.1 --port 8000
# In another terminal:
testcopilot doctor --config configs/deepseek_coder_local.json
```

**Hosted DeepSeek (Flash or Chat):**

```bash
read -rsp 'DeepSeek API key: ' DEEPSEEK_API_KEY; echo
export DEEPSEEK_API_KEY
testcopilot doctor --config configs/deepseek_flash_api.json
# Alternative hosted configuration:
testcopilot doctor --config configs/deepseek_chat.json
```

**Windows (PowerShell), for the current session only:**

```powershell
$env:OPENAI_API_KEY = Read-Host "OpenAI API key"
$env:DEEPSEEK_API_KEY = Read-Host "DeepSeek API key"
testcopilot doctor --config configs/deepseek_flash_api.json
```

Set only the key(s) needed by your chosen backend. The input commands above do not store credentials in the repository. On shared terminals, use a masked credential prompt or your environment's secret manager.

| Configuration | Backend |
| --- | --- |
| `configs/gpt4_turbo.json` | Hosted OpenAI (GPT-4 Turbo) |
| `configs/deepseek_coder_local.json` | Local DeepSeek-Coder-6.7B-Instruct |
| `configs/deepseek_flash_api.json` | Hosted DeepSeek Flash |
| `configs/deepseek_chat.json` | Hosted DeepSeek Chat |
| `configs/deepseek_flash_offline.json` | Hosted DeepSeek Flash with local context-model paths |
| `configs/mixed_models.json` | Example role-specific model settings |

Set `DEEPSEEK_LOCAL_API_KEY` only if your local server requires it. The hosted DeepSeek API (explicit backend `api`, `DEEPSEEK_API_KEY`, exact available API model ID) is a distinct mode; do not label its results as local 6.7B Coder. The example configuration `mixed_models.json` demonstrates how to assign different models to generation, validation and repair; it is an example, **not** a reconstructed historical configuration. Models must be accessible under the exact IDs specified. No substitution is performed automatically.

Context synthesis needs the configured SentenceTransformer and NLI checkpoints accessible locally or on the model hub. The first run may download weights. Provide a local checkpoint path in JSON for offline environments. `doctor` checks dependencies and key presence but does not verify model availability.

### Local context models with a hosted DeepSeek backend

The repository's `deepseek_flash_offline.json` currently contains machine-specific absolute paths. Replace them with paths on your own machine. The following example downloads the required context checkpoints once (network access required), then creates a portable local configuration:

```bash
python - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
import json

models = Path("models").resolve()
models.mkdir(exist_ok=True)
embedding = snapshot_download(
    "sentence-transformers/all-MiniLM-L6-v2",
    local_dir=str(models / "all-MiniLM-L6-v2"),
)
nli = snapshot_download(
    "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    local_dir=str(models / "DeBERTa-v3-base-mnli-fever-anli"),
)
cfg = json.loads(Path("configs/deepseek_flash_offline.json").read_text())
cfg.update(embedding_model=str(embedding), nli_model=str(nli))
Path("configs/deepseek_flash_portable.json").write_text(
    json.dumps(cfg, indent=2) + "\n"
)
PY

HF_HUB_OFFLINE=1 testcopilot doctor --config configs/deepseek_flash_portable.json
HF_HUB_OFFLINE=1 testcopilot run --input datasets/smoke/tasks.jsonl \
  --config configs/deepseek_flash_portable.json \
  --out "runs/smoke_offline_context_$(date +%Y%m%d_%H%M%S)" \
  --allow-model-calls
```

`HF_HUB_OFFLINE=1` disables Hugging Face Hub access, not hosted LLM API calls. The hosted generation/validation/repair model still requires network connectivity and a valid API key. To avoid hosted inference use the separately configured local DeepSeek-Coder backend.

Never commit API keys, `.env` files, or credentials. Model request/response logs contain task text and generated code; review before publication.

## 4. Run the entire function-level workflow

Synthetic demonstration (the example is not benchmark evidence):

```bash
testcopilot run \
  --input examples/tasks.jsonl \
  --config configs/gpt4_turbo.json \
  --out runs/demo_gpt \
  --allow-model-calls
```

This runs:
1. Initial pytest candidates from requirements and signature only.
2. Initial-test ranking (one representative initial test).
3. Contextual information synthesis (S-CGF): generated context, BM25/cosine filtering, generation and critic evaluation, NLI pruning, rewrite/regenerate if empty.
4. Abstract scenario generation (requirement, signature, representative, context).
5. Scenario-based pytest generation.
6. Static checks and seven-criterion LLM validation, with at most three repair calls and revalidation of the last repaired candidate.
7. Storage of final candidates, verdicts, retained suites and diagnostics. Optional post-hoc evaluation is a separate step.

The default **nonoracle** ranking selects the first statically admissible candidate. It is a reproducible non-oracle control, not a claim about the historical ranking configuration. To preserve your paper's existing selected representatives, use:

```bash
testcopilot run --input examples/tasks.jsonl \
  --representatives examples/representatives.jsonl \
  --config configs/gpt4_turbo.json --out runs/reuse_ranked \
  --allow-model-calls
```

For **oracle-informed ranking** (the distinction relevant to the manuscript), see Section 8. This distinction prevents undocumented recreation of historical ranking weights.

### Run the packaged benchmarks

Start with all three datasets' small smoke sample. Then set `DATA` to a single dataset or all 525 tasks for a full run.

```bash
DATA=datasets/smoke
# For a full run use one of:
# DATA=datasets/HumanEval
# DATA=datasets/MBPP
# DATA=datasets/LeetCode
# DATA=datasets/all

C=configs/gpt4_turbo.json
# Alternatively, choose configs/deepseek_flash_api.json
# or configs/deepseek_coder_local.json.

STAMP=$(date +%Y%m%d_%H%M%S)
RUN="runs/benchmark_generation_$STAMP"
MUT="runs/benchmark_mutants_$STAMP"
MET="runs/benchmark_metrics_$STAMP"

testcopilot run --input "$DATA/tasks.jsonl" --config "$C" \
  --out "$RUN" --allow-model-calls

testcopilot mutate --references "$DATA/references.jsonl" --out "$MUT"

# Execute untrusted generated code only in a disposable network-isolated environment.
testcopilot evaluate --input "$RUN/validation_results.jsonl" \
  --references "$DATA/references.jsonl" \
  --evaluation-mutants "$MUT/evaluation_mutants.jsonl" \
  --out "$MET" --coverage --jobs 1 --exec-timeout 30 \
  --accept-execution-risk

cat "$MET/per_task.csv"
cat "$MET/summary_by_dataset.csv"
cat "$MET/summary.json"
```

Transfer the artifacts from the generation environment to the disposable evaluation environment as needed, without transferring API keys. Mutation generation and evaluation require no LLM calls. A full generation run can consume considerable API tokens and time. For a quick check on a single dataset, use `--limit 2` (a generation limit, not a full-benchmark result).

**PowerShell smoke generation:**

```powershell
$stamp = Get-Date -Format yyyyMMdd_HHmmss
testcopilot run --input datasets/smoke/tasks.jsonl --config configs/deepseek_flash_api.json --out "runs/smoke_$stamp" --allow-model-calls
```

See [dataset provenance and instructions](TestCopilot_CLI/datasets/README.md) for the stable IDs, reference mapping and source checks.

## 5. Input format (HumanEval, MBPP, LeetCode or custom Python tasks)

CSV, JSONL, JSON array, and XLSX first sheet (for XLSX install table dependencies). Every task needs a stable unique ID, a functional requirement and a method declaration without a body:

```json
{"Dataset_ID":"HumanEval/0","Functional_Requirement":"...","Method_Signature":"def target(x: int) -> bool"}
```

Free functions are imported from `solution.py`. LeetCode instance methods use the declared `self` signature and `from solution import Solution`. A reference source must be a complete runnable Python module (including required helpers/imports). Repository-level tasks use the separate workflow in Section 10.

For historical workbooks, inspect actual headers and use **explicit** mapping:

```bash
python - <<'PY'
import pandas as pd
df = pd.read_excel("your_original_file.xlsx")
print(df.columns.tolist())
PY

# Change the quoted column names to match the actual source file.
testcopilot import-data --input your_original_file.xlsx --dataset HumanEval \
  --id-column Dataset_ID --requirement-column Functional_Requirement \
  --signature-column Signature --reference-column Code \
  --scenario-column Scenarios --candidate-column Testcases \
  --representative-column Ranked_Test_Case --out runs/import_he
```

Optional reference, candidate, scenario and representative columns can be omitted. If a signature is embedded in the requirement, omit `--signature-column` and inspect the projected tasks. If IDs overlap across datasets, use `--namespace-ids` consistently on all mapped artifacts. If historical files lack stable IDs, first establish an explicit verified ID mapping using the original dataset. The CLI refuses missing/duplicate IDs rather than assuming row-order correspondence. It does not invent canonical references or recover missing originals.

`import-data` produces `tasks.jsonl`, optionally `references.jsonl`, `existing_candidates.jsonl`, `representatives.jsonl`, plus CSV equivalents. Reference code is kept in a separate offline artifact.

## 6. Run any individual module

All generation/validation steps accept `--config`, `--limit`, `--dry-run` and explicit `--allow-model-calls`. Examples below use one task file.

```bash
T=examples/tasks.jsonl
C=configs/gpt4_turbo.json

testcopilot initial --input "$T" --config "$C" --out runs/initial --allow-model-calls

testcopilot rank --input "$T" --candidates runs/initial/initial_candidates.jsonl \
  --ranking nonoracle --out runs/rank

testcopilot context --input "$T" --config "$C" --out runs/context --allow-model-calls

testcopilot scenarios --input "$T" --config "$C" \
  --representatives runs/rank/representatives.jsonl \
  --contexts runs/context/context.jsonl --out runs/scenarios --allow-model-calls

testcopilot instantiate --input "$T" --config "$C" \
  --representatives runs/rank/representatives.jsonl \
  --contexts runs/context/context.jsonl --scenarios runs/scenarios/scenarios.jsonl \
  --out runs/generated --allow-model-calls

testcopilot validate --input "$T" --config "$C" \
  --candidates runs/generated/scenario_generated_tests.jsonl \
  --out runs/validated --allow-model-calls

testcopilot export-tests --input runs/validated/validation_results.jsonl \
  --out runs/python_tests
```

### Reuse completed stages and validate existing candidates

If a previous run has already exported representatives, you can skip initial generation and ranking. Use a new output directory and the same task IDs:

```bash
testcopilot run --input datasets/all/tasks.jsonl \
  --representatives runs/previous_run/representatives.jsonl \
  --config configs/gpt4_turbo.json \
  --out "runs/reuse_representatives_$(date +%Y%m%d_%H%M%S)" \
  --allow-model-calls
```

The path above is an example; substitute the actual completed artifact. This runs context synthesis, scenario generation, instantiation and validation again; it is not an automatic resume or append operation. If additional stage outputs already exist, invoke only the next required stage with its saved inputs (commands above). Check stage error files and task-ID coverage before reuse.

```bash
testcopilot validate --input examples/tasks.jsonl \
  --config configs/gpt4_turbo.json \
  --candidates examples/existing_candidates.jsonl \
  --out runs/validate_existing --allow-model-calls
```

Previously generated scenario-based tests can enter at `validate` directly, using the original requirement, signature and scenarios. Validation consumes only `(r,m,s,t)` and its own static/semantic feedback; no reference source or execution outcome is passed to that module or the repair module. A PASS is criterion-based LLM judgment, not proof of semantic correctness.

## 7. Offline mutation evaluation (no model calls)

**Security:** generated tests/reference modules are arbitrary executable Python. The evaluator launches subprocesses with temporary working directories, stripped inherited API credentials, resource limits where supported and timeouts. This is not a secure sandbox. Run evaluation inside a disposable network-disabled VM/container without secrets, host mounts or valuable files. Review code and dependencies first.

Generate new mutants from an explicit reference mapping:

```bash
testcopilot mutate --references examples/references.jsonl --dataset HumanEval \
  --cap 15 --out runs/mutants
```

The original repo V3 operators are used (AST operators for HumanEval and MBPP; text substitutions with executable AST/compilation checks for LeetCode). Retained defaults: 15 per HE/MBPP task; 40 per LeetCode task. The manifest records candidate generation, invalid/duplicate/retained status, operator, site, source hashes and equivalence status NOT_ASSESSED; manual exclusions = 0. These are caps, not a guarantee of that number of valid mutants.

To use existing archived mutants, provide a separate JSONL/CSV file with matching `Dataset_ID`, unique `mutant_id`, complete `code`, `operator`, and preferably reference/mutant SHA-256. Retained mutants must compile; unchanged and duplicate source records are rejected.

Evaluate the exact example suite without API calls:

```bash
testcopilot evaluate --input examples/existing_candidates.jsonl \
  --references examples/references.jsonl \
  --evaluation-mutants examples/evaluation_mutants.jsonl \
  --out runs/demo_metrics --coverage --jobs 1 --exec-timeout 30 \
  --accept-execution-risk
```

For a real run, replace the three paths with your validated suite, verified reference sources, and the selected evaluation mutant pool. A combined run is also supported (only in an appropriately restricted disposable environment prepared for both generation and execution; separate evaluation is recommended to keep secrets absent):

```bash
testcopilot run --input examples/tasks.jsonl \
  --config configs/gpt4_turbo.json --out runs/demo_combined \
  --evaluate --references examples/references.jsonl \
  --evaluation-mutants examples/evaluation_mutants.jsonl \
  --allow-model-calls --accept-execution-risk --coverage \
  --jobs 1 --exec-timeout 30
```

Offline and LLM prompt contexts remain separate.

### Metric semantics

The integrated evaluator is based on the supplementary paired information-isolation protocol. It records pytest reference suite and per-test outcomes, then runs the same suite on each retained mutant, including reference-failing suites for FAR.

- MS for a reference-passing suite: killed / all attempted retained mutants × 100. A kill is a matched determinate mutant suite with a test failure. Inconclusive outcomes are separately recorded and remain in the attempted denominator; resolved-only and upper-bound MS are also reported.
- FAR: among distinct test-case identifiers failing at least one matched mutant run with a PASS/FAIL reference counterpart, the fraction that also fail on the reference × 100. Count each test once across mutants. PASS/PASS is not a false alarm. No denominator is reported as undefined, not zero.
- Statement and branch coverage: coverage.py on the reference, not an LLM estimate.
- Report per task, macro means over defined tasks, pooled denominators, executed counts, and excluded/missing outcomes. The JUnit evaluator treats testcase failures as failures; the repository V3 audit uses target-executing assertion/pytest.fail as its narrower kill rule. Do not mix the two sets of results.
- Existing paired legacy scripts can calculate the historical families of coverage, TCE, DDP, FAR and maintainability from their original input schemas; their definitions and historical assumptions are distinct (Section 9).

## 8. Oracle-informed ranking (optional, explicitly separate pools)

Generate a supplementary ranking pool disjoint from the evaluation pool by normalized AST and source hash:

```bash
testcopilot ranking-pool --references examples/references.jsonl \
  --evaluation-mutants examples/evaluation_mutants.jsonl --cap 10 --seed 42 \
  --out runs/ranking_pool

testcopilot rank --input examples/tasks.jsonl \
  --candidates runs/initial/initial_candidates.jsonl --ranking oracle \
  --references examples/references.jsonl \
  --ranking-mutants runs/ranking_pool/ranking_mutants.jsonl \
  --evaluation-mutants examples/evaluation_mutants.jsonl \
  --out runs/rank_oracle --accept-execution-risk
```

For a packaged benchmark, the following performs the oracle-informed ranking and subsequent pipeline using fresh, separate mutant pools:

```bash
DATA=datasets/smoke
C=configs/gpt4_turbo.json
STAMP=$(date +%Y%m%d_%H%M%S)
MUT="runs/oracle_eval_mutants_$STAMP"
RANK="runs/oracle_ranking_pool_$STAMP"
RUN="runs/oracle_generation_$STAMP"

testcopilot mutate --references "$DATA/references.jsonl" --out "$MUT"
testcopilot ranking-pool --references "$DATA/references.jsonl" \
  --evaluation-mutants "$MUT/evaluation_mutants.jsonl" \
  --cap 10 --seed 42 --out "$RANK"

testcopilot run --input "$DATA/tasks.jsonl" --config "$C" \
  --ranking oracle --references "$DATA/references.jsonl" \
  --ranking-mutants "$RANK/ranking_mutants.jsonl" \
  --evaluation-mutants "$MUT/evaluation_mutants.jsonl" \
  --out "$RUN" --allow-model-calls --accept-execution-risk
```

Alternatively, run `initial` first, perform `rank --ranking oracle` in an isolated execution environment, then pass only `representatives.jsonl` to the remaining LLM stages. This staged approach is preferable when separating the API and code-execution environments. Evaluate final candidates using the held-out evaluation pool from `$MUT`, not the ranking pool. Keep the generated manifests and audit files.

The supplementary selection function gates on reference pass and ranks on the recorded score `10000*K + 10*MS + statement_coverage + branch_coverage`. Only selected representative test text, not its scores, source code or execution details, is exported to generation. Oracle-informed ranking may indirectly influence subsequent generation; it is not a strict oracle-free end-to-end experiment. This specific score comes from the supplementary isolation package, **not** from verified historical ranking weights.

## 9. Repository script adapters

These retain the repository's native arguments and distinct protocols:

```bash
testcopilot upstream gpt-validation -- --help
testcopilot upstream deepseek-validation -- --help
testcopilot upstream mutation-audit-v3 -- --help
testcopilot upstream legacy-scenarios -- --help
testcopilot upstream legacy-scenario-metrics -- --help
testcopilot upstream legacy-paired-metrics -- --help
```

For forensic comparison on old artifacts, the V3 audit includes implementation-aware mapping, operator-level accounting, reference eligibility, baseline common-set and mutation result tables. Example **manifest-only** command (replace paths with actual source files):

```bash
testcopilot upstream mutation-audit-v3 -- \
  --human HumanEval_final.csv --mbpp MBPP_final.csv --leetcode LeetCode_final.csv \
  --human-reference humaneval.jsonl --mbpp-reference mbpp.jsonl \
  --human-tests Testcases --mbpp-tests Testcases --leetcode-tests Fixed_Testcases \
  --out runs/v3_manifest --manifest-only
```

For actual V3 execution remove `--manifest-only` and add `--accept-execution-risk` after the adapter name; use a disposable environment. The legacy paired metrics command uses its own explicit buggy/fixed input schema and does not reconstruct mutation score from absent historical mutant logs:

```bash
testcopilot upstream legacy-paired-metrics --accept-execution-risk -- \
  --input_csv original_leetcode_agent_rows.csv --out_csv runs/legacy_metrics.csv \
  --timeout_sec 60
```

Create parent directories first when invoking scripts that expect a CSV output filename. Consult each script's help, source and schema; they are not interchangeable with the integrated pipeline.

## 10. Real-project testing

This is deliberately **separate** from the isolated function-level pipeline. Repository generation may see buggy source context; the original Django buggy validation adapter may supply runtime feedback to repair. Do not describe this path as source/outcome-isolated.

Existing SWE-bench/Django tasks require original task metadata, issue description, buggy and fixed repository worktrees, dependency environments and patches. Prepare these using the original real-project replication package; the CLI does not fetch or alter all 50 historical projects automatically. Inspect the native scripts before use.

```bash
testcopilot upstream real-generate -- --help
testcopilot upstream real-validate-buggy -- --help
testcopilot upstream real-validate-fixed -- --help

# Only when paths, repository revisions, conda environments and model are prepared:
testcopilot upstream real-generate -- \
  --task-dir /path/to/swebench_django_11133 \
  --out-dir runs/real_generated --max-repair-rounds 3

testcopilot upstream real-validate-buggy --accept-execution-risk -- \
  --task-dir /path/to/swebench_django_11133 \
  --generated-dir runs/real_generated --out-dir runs/real_buggy --max-retries 2

testcopilot upstream real-validate-fixed --accept-execution-risk -- \
  --task-dir /path/to/swebench_django_11133 \
  --validation-dir runs/real_buggy --out-dir runs/real_fixed
```

The original adapter uses `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL` and `DEEPSEEK_BASE_URL` environment variables. Set exact values for your experiment. This workflow is intended to expose repository-level defects, not generate a production patch.

## 11. Outputs and reproducibility

| Artifact | Contents |
|---|---|
| cli_run.json | CLI version, command, config, Python version, input SHA-256 |
| tasks.jsonl/csv | Projected task IDs, requirements and signatures |
| initial_candidates.jsonl/csv | Initial candidates and their stable order |
| ranking_audit.jsonl/csv | Eligibility, selected ID and local ranking diagnostics; offline only |
| representatives.jsonl/csv | Selected test source, without ranking metrics |
| context.jsonl/csv | Refined context and S-CGF iteration history |
| scenarios.jsonl/csv | Abstract scenarios |
| scenario_generated_tests.jsonl/csv | Candidate pytest suites with requirements/signatures/scenarios |
| validation_results.jsonl/csv | Initial source, final candidate, final V1–V7 verdict, repairs, diagnostic fields and trace |
| retained_tests.jsonl/csv | Only candidates that passed both checks |
| *_errors.jsonl/csv | Stage failures; missing results not silently converted to success |
| model_calls.jsonl, generation_trace.jsonl | Request/response hashes, raw model text, configured and reported IDs, usage when available |
| mutant_manifest.jsonl/csv | Generated variants and status, including invalid and duplicates |
| per_task.csv, mutant_outcomes.csv, test_case_outcomes.csv, summary.json | Offline execution and metric accounting |
| execution_accounting_by_operator.csv, summary_by_dataset.csv | Operator status counts and per-dataset metrics |
| export_index.csv | ID-to-Python-file mapping and hashes |

Every CLI command has `--help`. For an environment-assisted test, run `testcopilot self-test`; the optional actual pytest test is skipped when pytest is unavailable. Full live-model and benchmark reruns are not bundled as fake results; run them on your own configured server.

## 12. Replication artifacts and further documentation

| Resource | Location |
| --- | --- |
| CLI usage and all command options | [CLI README](TestCopilot_CLI/README.md) |
| Configuration parameters and role-specific settings | [Configuration reference](TestCopilot_CLI/docs/CONFIGURATION.md) |
| Architecture, validation criteria and provenance | [Implementation](TestCopilot_CLI/docs/IMPLEMENTATION.md) |
| Dataset preparation and membership | [Dataset documentation](TestCopilot_CLI/datasets/README.md) |
| CLI verification and its scope | [Verification record](TestCopilot_CLI/docs/VERIFICATION.md) |
| Retrospective mutation accounting | [Mutation Audit](LLM-Based%20Evaluation/Mutation_Audit/) |
| Controlled temperature and repair-budget study | [Repair Loop 3×3](LLM-Based%20Evaluation/Reviewer2_Concern7_Repair_Loop_3x3/) |
| Matched-budget component ablation | [Matched Budget Ablation](Matched_Budget_Ablation/) |
| Real-project task and regression artifacts | [Real Project Validation](Real_project_validation/) |
| Paired real-project analysis | [Baseline Comparison](Real_project_validation/baseline_comparison/) |

The repository preserves historical data and supplementary experiments separately. Report the exact model, configuration, dataset IDs, ranking policy, mutant pools, run logs, failure counts and execution environment when presenting newly generated results. Do not interpret a successful CLI run, static checks, or semantic validation PASS as proof of reproduction of the paper's empirical results.

## Command reference

Use `testcopilot --help` for the complete installed command list and `testcopilot COMMAND --help` for options.

| Command | Purpose |
| --- | --- |
| `doctor` | Check environment and configuration |
| `self-test` | Offline synthetic self-tests |
| `prepare` | Project requirement/signature inputs |
| `import-data` | Explicitly map historical or custom data columns |
| `initial` | Generate initial test candidates |
| `rank` | Select representative initial tests |
| `context` | Synthesize scenario context |
| `scenarios` | Generate abstract scenarios |
| `instantiate` | Generate executable tests from scenarios |
| `validate` | Static and semantic validation, bounded repair |
| `run` | Complete function-level pipeline |
| `mutate` | Generate evaluation mutant pool |
| `ranking-pool` | Generate disjoint ranking mutant pool |
| `evaluate` | Offline mutation and coverage evaluation |
| `export-tests` | Export retained pytest suites |
| `upstream` | Access legacy/research workflow adapters |

## Citation

If you use this software or replication package, please cite the associated manuscript, *Scenario-Driven Test Case Generation via a Structured LLM Pipeline*. Publication metadata should be taken from the final published version when available.

