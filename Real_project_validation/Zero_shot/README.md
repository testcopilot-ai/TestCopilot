# Zero-Shot DeepSeek: Real-Project Validation

This replication package contains the available original
experimental artifacts for zero-shot DeepSeek test generation
and validation on SWE-bench real-project tasks.

## Repository Structure

- scripts/: Original experimental scripts.
- generated_tests/: Generated test suites and original prompts.
- validation_results/: Execution logs, patch application logs,
  and individual validation summaries.
- task_metadata/: Original task metadata.
- environment/: Current server environment configurations,
  dependency versions, and system information.
- zeroshot_deepseek_validation_summary.json:
  Original aggregate experimental results.
- task_level_results.csv:
  Derived task-level execution accounting.

## Experimental Results

| Metric | Count |
|---|---:|
| Task records | 50 |
| Generated test suites | 50 |
| Successful patch applications | 14 |
| Failed patch applications | 36 |
| Fixed-version execution attempts | 14 |
| Fixed-version passes | 2 |
| Regression suite supported by execution logs | 1 |

## Regression Example

Task: sympy__sympy-17630

- Buggy version: 5 failed tests.
- Fixed version: 5 passed tests.
- Developer patch application: successful.

## Environment Setup

The available Conda environment configurations can be
used to attempt environment reconstruction:

    conda env create -f environment/furqan_env.yml

    conda env create -f environment/auto-code-rover.yml

The exported configurations represent current server
snapshots and are not guaranteed to reproduce the exact
historical experimental environments.

## Reproduction

The original generation and evaluation scripts are
provided under scripts/.

Their original filesystem paths must be adapted to
the reproduction machine. Repository checkouts,
base commits, developer patches, and project-specific
dependencies must be prepared before execution.

API credentials must be configured separately.

## Evaluation Limitations

For 36 tasks, developer patch application failed,
preventing fixed-version execution.

The original evaluator assigned return code 999 to
these unresolved executions. The original JSON
is preserved unchanged, while the derived CSV
distinguishes patch failures from executed outcomes.

These results provide descriptive experimental
evidence rather than a definitive comparative
assessment across all tasks.

