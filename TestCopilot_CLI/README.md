# TestCopilot — command-line interface

An installable Python interface for **Scenario-Driven Test Case Generation with TestCopilot**, with a staged function-level pipeline and adapters for the repository's real-project and research workflows.

This release packages the existing TestCopilot repository and the supplementary information-isolation implementation into a reusable interface. It does **not** replace historical data, re-create historical execution records, or assert that a new run reproduces any published table. The historical and supplementary protocols are identified separately in [Implementation and provenance](docs/IMPLEMENTATION.md).

## 1. Installation

Python 3.10 or higher. Linux is recommended for process timeouts, execution isolation, and local model inference.

On your lab server, extract this directory into the TestCopilot repository (or any other directory):

```bash
cd ~/ScenarioGenerated/TestCopilot_CLI
conda activate furqan_env
python -m pip install -e '.[all]'
testcopilot --version
testcopilot doctor --config configs/gpt4_turbo.json
testcopilot self-test
```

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

Both commands only inspect and project task inputs. They do not connect to a model or execute a target. Output directories must be new or empty: this avoids silently overwriting old experiments.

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

Set `DEEPSEEK_LOCAL_API_KEY` only if your local server requires it. The hosted DeepSeek API (explicit backend `api`, `DEEPSEEK_API_KEY`, exact available API model ID) is a distinct mode; do not label its results as local 6.7B Coder. The example configuration `mixed_models.json` demonstrates how to assign different models to generation, validation and repair; it is an example, **not** a reconstructed historical configuration. Models must be accessible under the exact IDs specified. No substitution is performed automatically.

Context synthesis needs the configured SentenceTransformer and NLI checkpoints accessible locally or on the model hub. The first run may download weights. Provide a local checkpoint path in JSON for offline environments. `doctor` checks dependencies and key presence but does not verify model availability.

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

For **oracle-informed ranking**, see Section 8. This distinction prevents undocumented recreation of historical ranking weights.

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

For a real run, replace the three paths with your validated suite, verified reference sources, and the selected evaluation mutant pool. A combined `run ... --evaluate --references ... --evaluation-mutants ... --accept-execution-risk` is also supported, but offline and LLM contexts remain separate.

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

## 12. Repository placement

Unpack under `TestCopilot/TestCopilot_CLI/`. Commit the **directory contents**, including `src/`, `configs/`, `examples/`, `tests/`, `docs/`, `README.md` and `pyproject.toml`, not only a zip archive. Keep old datasets, scripts, replication packages and results in their existing locations. See [implementation details](docs/IMPLEMENTATION.md), [config reference](docs/CONFIGURATION.md), [testing record](docs/VERIFICATION.md) and [reviewer response draft](docs/REVIEWER_RESPONSE.md).
