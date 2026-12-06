# Real-Project Validation of TestCopilot

This directory contains the real-project evaluation of **TestCopilot**, a scenario-driven, agent-based approach to Python unit test generation. The evaluation extends the function-level experiments to real, multi-file Python repositories with project-specific dependencies and test infrastructure.

The final cohort comprises **50 task instances**: 48 SWE-bench instances and two historical Django tickets. The objective is to assess whether generated regression test suites expose the reported defect on the buggy checkout and pass after the corresponding developer fix. TestCopilot generates tests, not production-code patches.

## 1. Final evaluation results

| Measure | Number of tasks/suites | Percentage of the full cohort |
| --- | ---: | ---: |
| Total task instances | 50 | 100.00% |
| Generated test suites | 46 | 92.00% |
| Validated task suites | 37 | 74.00% |
| Strictly valid regression suites | 20 | 40.00% |
| Evaluated but not valid regression suites | 17 | 34.00% |
| Generated but not executed | 9 | 18.00% |
| No generated test artifact | 4 | 8.00% |

The four mutually exclusive outcome categories are 20 valid, 17 evaluated non-valid, 9 generated but unexecuted, and 4 without generated artifacts. They sum to 50. The strict valid-regression rate is **20/50 (40.00%)** over the complete cohort, **20/46 (43.48%)** over generated suites, and **20/37 (54.05%)** over evaluated suites. These are task-level suite counts, not counts of individual test methods.

### 1.1 Cohort composition and selection

The cohort includes tasks from Django, Astropy, Matplotlib, Seaborn, Flask, Requests, PVLib, xarray, Pydicom, PyVista, SQLFluff and SymPy. The definitive membership is recorded in the final cohort CSV, rather than inferred from the folder numbering.

Three original Astropy tasks (`astropy__astropy-13033`, `astropy__astropy-13438`, `astropy__astropy-14379`) failed on both buggy and fixed versions and were subsequently replaced by three already validated Django tasks. This is a post-validation change to the cohort, not an outcome-independent random sample. The reported rates therefore describe the final curated cohort; they should not be interpreted as an unbiased estimate of performance on the original sample or the full SWE-bench benchmark.

The three replacement tasks are included in the 50-task total and in the 20 valid regression suites. They must not be counted again as an additional evaluation.

### 1.2 Detailed Django cases

| Task ID | Behavior under test | Test methods | Buggy | Fixed |
| --- | --- | ---: | --- | --- |
| `django__django-11133` | `HttpResponse` handles `memoryview` content as bytes | 5 | FAIL | PASS |
| `django_32332` | `ForeignKey` synchronization when a non-numeric primary key is assigned after relation assignment | 6 | FAIL | PASS |
| `django_32347` | `ModelChoiceField` invalid-choice errors include the submitted value | 6 | FAIL | PASS |

These three suites contain 17 test methods in total. They are examples of the regression behavior observed in the real-project evaluation, not 17 additional successful task instances.

## 2. Repository structure

The real-project evaluation is organized directly under `Real_project_validation/` in the TestCopilot repository:

```text
Real_project_validation/
├── README.md
├── tasks/                               # 50 active task directories
│   ├── ...
│   ├── 051_django__django-11133/
│   ├── 052_django_32332/
│   └── 053_django_32347/
├── selection/
│   ├── swebench_balanced_50_LOCAL.csv
│   ├── final_replaced_50_validation_results.csv
│   └── final_replaced_50_validation_summary.json
├── audit/
│   └── artifact_audit_50.csv
├── scripts/
│   ├── candidates/
│   └── workspace/
├── environment/
│   └── testcopilot_all39_pip_freeze.txt
└── validation_evidence/
    └── django_three_task_logs/
```

The directory also retains the original Django case-study folders and associated scripts. These are historical artifacts, not additional members of the 50-task cohort.

Task directories contain available issue descriptions, repository metadata, scenario outputs, generated tests, repair artifacts and validation evidence. Artifact availability varies by task. For the three Django replacement tasks, `generation/canonical_generated_test.py` is the test suite to replay, `input/task_metadata_public.json` records source revisions, and `validation/paired_validation.json` records the paired outcome.

The following files provide the dataset composition and experimental results:

- [Selected real-world tasks](selection/swebench_balanced_50_LOCAL.csv)
- [Task-level validation results](selection/final_replaced_50_validation_results.csv)
- [Overall evaluation results](selection/final_replaced_50_validation_summary.json)

The [artifact audit](audit/artifact_audit_50.csv) and [Django execution logs](validation_evidence/django_three_task_logs/) provide supporting evidence. Historical audits and intermediate outputs are not alternative definitions of the final cohort. The cohort CSV has incomplete base-commit and issue-description fields for some tasks; use the corresponding task artifacts when available. The per-task results also contain zero-valued method counts for 34 generated suites; these fields should not be used to infer the total number of individual tests without inspecting the corresponding artifacts.

## 3. TestCopilot workflow

```text
Issue description + buggy repository context
                      ↓
               Scenario Generator
                      ↓
          Requirement-aligned scenarios
                      ↓
          Scenario-Based Test Generator
                      ↓
             Initial generated tests
                      ↓
                 Informant Agent
                      ↓
       Accepted? ── No ──→ Fixer Agent
          │                    │
          │            Repaired tests
          │                    │
          │        Return to Informant Agent
         Yes
          ↓
  Final test suite / buggy-side execution and repair
          ↓
  Freeze the final test suite
          ↓
  Paired buggy and fixed checkout execution
          ↓
  Strict regression classification
```

The Scenario Generator derives behavioral scenarios from the issue and available buggy source. The Scenario-Based Test Generator converts these scenarios into executable tests. The Informant Agent checks requirement alignment, assertion quality, syntax and testing methodology; the Fixer Agent repairs the tests using feedback. Local execution errors may also be used for buggy-side repair.

For a leakage-controlled run, provide only pre-fix information to the generation and repair agents. The official developer patch, fixed source, developer-written regression tests and SWE-bench fail-to-pass information belong exclusively to the validation stage. Some historical scripts serialize task metadata directly into prompts; therefore, use an explicitly sanitized metadata input and inspect the source context and recorded prompts before making a leakage-free claim about any run. The archived results alone do not establish this property.

## 4. Installation and environment setup

### 4.1 Clone the artifact repository

Run the commands below in a Linux shell (or WSL on Windows). Git, Conda and a working Python installation are required. Docker is needed only if using the official SWE-bench container workflow, rather than the local project-specific execution described here.

```bash
git clone https://github.com/testcopilot-ai/TestCopilot.git
cd TestCopilot/Real_project_validation
export RV_ROOT="$PWD"
export DATA_ROOT="$RV_ROOT"
export WORK_ROOT="$HOME/testcopilot_real_project_runs"
mkdir -p "$WORK_ROOT"
```

All remaining commands assume that `RV_ROOT`, `DATA_ROOT` and `WORK_ROOT` have been set as above. Work outside the archived artifact directories so that the original results remain unchanged.

### 4.2 Test generation environment

The original research setup used `furqan_env` (Python 3.10.13) for orchestration and `testcopilot_all39` (Python 3.9.25) for a number of execution runs. The latter was not a universal environment for every SWE-bench task.

A minimal environment for the archived Django generation script can be created as follows:

```bash
conda create -n testcopilot-generation python=3.10.13 pip -y
conda activate testcopilot-generation
python -m pip install requests
```

This is a minimal setup for the archived Django generator, not a complete lockfile for the original experiment. The repository does not currently include a Conda YAML export of `furqan_env`.

For a new generation run, configure the DeepSeek API using your own credentials. Do not commit credentials to the repository.

```bash
read -rsp 'DeepSeek API key: ' DEEPSEEK_API_KEY; echo
export DEEPSEEK_API_KEY
export DEEPSEEK_BASE_URL="https://api.deepseek.com/v1"
export DEEPSEEK_MODEL="deepseek-coder"
```

The model identifier above is the one documented in the original Django workflow. For a fresh API run, confirm that the endpoint still supports the intended model; a substitute model is a changed experimental configuration. Replaying archived generated tests does not require an LLM API key.

### 4.3 SWE-bench and project execution environments

SWE-bench task execution requires project-specific dependencies and source revisions. A single Python environment or global `requirements.txt` is not sufficient to reproduce all tasks.

The original environment names included:

| Environment | Role |
| --- | --- |
| `furqan_env` | Generation/orchestration |
| `swe-bench` | SWE-bench tooling |
| `testcopilot_all39` | Shared Python 3.9 execution environment |
| `testcopilot_requests39` | Requests compatibility environment |
| `setup_django__django__3.0` | Django SWE-bench case 11133 |
| `setup_django_32332` | Historical Django ticket 32332 |
| `setup_django_32347` | Historical Django ticket 32347 |
| Project-specific compatibility environments | Astropy, Flask, Matplotlib and xarray |

The published [dependency snapshot](environment/testcopilot_all39_pip_freeze.txt) records packages in the shared Python 3.9 environment. Inspect it before installation:

```bash
sed -n '1,60p' "$RV_ROOT/environment/testcopilot_all39_pip_freeze.txt"
conda env list
```

The snapshot is not a universal lockfile and may contain editable installations, local paths or platform-specific packages. The current repository does not include complete Conda YAML exports for the three Django environments or other project-specific environments. If the original environments are unavailable, reconstruct the relevant dependencies using the task's recorded source revision and its upstream installation instructions. The environment names in the table are the original names; if you recreate an environment under another name, set `TASK_ENV` accordingly. A minimal generation environment alone is insufficient for the execution commands in Sections 6 and 7.

For official SWE-bench tooling and task setup, consult the [SWE-bench repository](https://github.com/SWE-bench/SWE-bench) and [documentation](https://www.swebench.com/). Use the corresponding task revision and dependency configuration. The local TestCopilot regression validation is distinct from the standard SWE-bench patch-resolution metric; do not pass generated tests to the official harness as though they were candidate production patches.

## 5. Inspect and verify the final 50-task results

This step requires only Python's standard library. It does not execute tests or call an LLM. Run it immediately after extracting or cloning the artifact:

```bash
cd "$RV_ROOT"
python - <<'PY'
import csv
import json
import re
from collections import Counter
from pathlib import Path

root = Path('.')
sel = root / 'selection'

def read_csv(name):
    with (sel / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

cohort = read_csv('swebench_balanced_50_LOCAL.csv')
results = read_csv('final_replaced_50_validation_results.csv')
summary = json.loads((sel / 'final_replaced_50_validation_summary.json').read_text())
id_key = next(k for k in ('instance_id', 'task_id', 'instance', 'id') if k in cohort[0])
cohort_ids = {r[id_key].strip() for r in cohort}
result_ids = {r['instance_id'].strip() for r in results}
task_dirs = [p for p in (root / 'tasks').iterdir()
             if p.is_dir() and re.match(r'^\d{3}_', p.name)]
folder_ids = {p.name[4:] for p in task_dirs}
assert len(cohort) == len(results) == len(task_dirs) == 50
assert len(cohort_ids) == 50 and cohort_ids == result_ids == folder_ids

expected = {'VALID_REGRESSION': 20, 'NOT_VALID_REGRESSION': 17,
            'GENERATED_NOT_EXECUTED': 9, 'NO_GENERATED_TEST': 4}
counts = Counter(r['task_status'] for r in results)
assert counts == expected, counts
generated = sum(int(r['generated_test_suites']) for r in results)
valid = sum(r['valid_regression'].strip().upper() == 'TRUE' for r in results)
validated = counts['VALID_REGRESSION'] + counts['NOT_VALID_REGRESSION']
assert (generated, validated, valid) == (46, 37, 20)
assert summary['cohort_size'] == 50
assert summary['generated_test_suites'] == generated
assert summary['validated_task_suites'] == validated
assert summary['strict_valid_regression_suites'] == valid

print('Final cohort verification passed.')
print('Status distribution:', dict(counts))
print(f'Generated: {generated}/50; validated: {validated}/50')
print(f'Strict valid regressions: {valid}/50 ({100*valid/50:.2f}%)')
print(f'Among generated: {100*valid/generated:.2f}%')
print(f'Among evaluated: {100*valid/validated:.2f}%')
print('\nValid task IDs:')
for row in results:
    if row['task_status'] == 'VALID_REGRESSION':
        print(row['instance_id'])
PY
```

This checks internal consistency of the recorded results; it does not independently prove that the reported tests fail and pass on the corresponding revisions.

## 6. Replay the three validated Django cases

The following commands replay the **same archived test suite** on separate buggy and fixed checkouts, using the revisions recorded in each task's public metadata. They do not regenerate or repair the tests. Recreate the corresponding Conda environments first (Section 4.3). The commands require Git access to Django's upstream repository and the dependencies needed by its native test runner.

### 6.1 Prepare the two source checkouts and execute the suite

Choose one task at a time by setting `TASK` and `TASK_ENV` to the matching values:

```bash
# Case 1: HttpResponse memoryview handling
export TASK=051_django__django-11133
export TASK_ENV=setup_django__django__3.0

# Case 2 (alternative):
# export TASK=052_django_32332
# export TASK_ENV=setup_django_32332

# Case 3 (alternative):
# export TASK=053_django_32347
# export TASK_ENV=setup_django_32347
```

Then run this block in Bash:

```bash
(
set -euo pipefail
TASK_DIR="$DATA_ROOT/tasks/$TASK"
META="$TASK_DIR/input/task_metadata_public.json"
TEST="$TASK_DIR/generation/canonical_generated_test.py"
case "$TASK" in
    051_django__django-11133) MODULE=test_generated_django__django_11133 ;;
    052_django_32332) MODULE=test_generated_django_32332 ;;
    053_django_32347) MODULE=test_generated_django_32347 ;;
    *) echo "Unknown Django task: $TASK" >&2; exit 1 ;;
esac
test -f "$META" && test -f "$TEST"

BASE_COMMIT=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_commit"])' "$META")
FIXED_COMMIT=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["fixed_commit"])' "$META")
RUN=$(mktemp -d "$WORK_ROOT/${TASK}.XXXXXX")

# Separate clean checkouts; original artifacts are never modified.
git clone https://github.com/django/django.git "$RUN/upstream"
git -C "$RUN/upstream" worktree add --detach "$RUN/buggy" "$BASE_COMMIT"
git -C "$RUN/upstream" worktree add --detach "$RUN/fixed" "$FIXED_COMMIT"

for SIDE in buggy fixed; do
    REPO="$RUN/$SIDE"
    TARGET="$REPO/tests/testcopilot_generated"
    mkdir -p "$TARGET"
    touch "$TARGET/__init__.py"
    cp "$TEST" "$TARGET/$MODULE.py"
    cmp "$TEST" "$TARGET/$MODULE.py"

    # Use the selected checkout on PYTHONPATH, as in the archived Django logs.
    (
        cd "$REPO"
        conda run -n "$TASK_ENV" env PYTHONPATH="$REPO" python -c \
          'import django,pathlib; p=pathlib.Path(django.__file__).resolve(); print(p); assert pathlib.Path.cwd().resolve() in p.parents'
        # A non-zero exit on the buggy checkout is expected, so capture it.
        set +e
        conda run -n "$TASK_ENV" env PYTHONPATH="$REPO" python tests/runtests.py \
            "testcopilot_generated.$MODULE" --verbosity 2 \
            > "$RUN/${SIDE}.log" 2>&1
        RC=$?
        set -e
        printf '%s\n' "$RC" > "$RUN/${SIDE}.exitcode"
    )
done

# Prove the two executed test files are identical.
sha256sum "$RUN/buggy/tests/testcopilot_generated/$MODULE.py" \
          "$RUN/fixed/tests/testcopilot_generated/$MODULE.py"
for SIDE in buggy fixed; do
    echo "===== $SIDE ====="
    cat "$RUN/${SIDE}.exitcode"
    tail -n 30 "$RUN/${SIDE}.log"
done
printf '\nReplay artifacts: %s\n' "$RUN"
)
```

Repeat for the other two cases by changing `TASK` and `TASK_ENV`. The expected archived result is a defect-revealing failure on the buggy checkout followed by a successful fixed-version run. The published logs record five assertion failures for case 11133, six foreign-key constraint errors (`django.db.utils.IntegrityError`) for case 32332, and six assertion failures for case 32347. Case 32332 exposes the reported defect through an exception during model saving, rather than an assertion failure. Inspect the logs: a non-zero exit code caused by imports, setup failures or timeouts is not a valid regression. The fixed-version logs record 5, 6 and 6 passing tests respectively. See the [paired execution logs](validation_evidence/django_three_task_logs/).

### 6.2 Regenerate tests for a Django task (optional)

Regeneration is a separate experiment and can produce different tests because of model and API variability. It must not overwrite the canonical suite or be substituted for the archived results.

With the generation environment and API configuration from Section 4.2, select case 11133 and prepare a buggy-only checkout and a minimal prompt-safe metadata file:

```bash
conda activate testcopilot-generation
export TASK_DIR="$DATA_ROOT/tasks/051_django__django-11133"
export GEN_RUN=$(mktemp -d "$WORK_ROOT/django11133_generation.XXXXXX")
export BUGGY="$GEN_RUN/buggy"
export INPUT="$GEN_RUN/input"
mkdir -p "$INPUT"
git clone https://github.com/django/django.git "$BUGGY"
BASE_COMMIT=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["base_commit"])' "$TASK_DIR/input/task_metadata_public.json")
git -C "$BUGGY" checkout --detach "$BASE_COMMIT"

python - <<'PY'
import json, os, shutil
from pathlib import Path
src = Path(os.environ['TASK_DIR'])
dst = Path(os.environ['INPUT'])
meta = json.loads((src / 'input/task_metadata_public.json').read_text())
issues = sorted((src / 'input').rglob('issue.md'))
assert len(issues) == 1, 'Identify the original issue.md explicitly.'
shutil.copyfile(issues[0], dst / 'issue.md')
# Deliberate allowlist; no patch, fixed commit or developer test data.
safe = {k: meta[k] for k in ('task_id', 'repo', 'version', 'base_commit') if k in meta}
safe['repo_path'] = os.environ['BUGGY']
safe['project'] = 'django/django'
safe['env_name'] = 'setup_django__django__3.0'
(dst / 'metadata.json').write_text(json.dumps(safe, indent=2) + '\n')
PY

SCRIPT="$DATA_ROOT/scripts/candidates/generate_swebench_scenarios_agents.py"
python "$SCRIPT" --help
python "$SCRIPT" \
    --task-dir "$INPUT" \
    --out-dir "$GEN_RUN/generated" \
    --max-files 8 \
    --max-chars-per-file 5000 \
    --max-repair-rounds 3
```

These arguments match the published [Django generation script](scripts/candidates/generate_swebench_scenarios_agents.py). The original script serializes metadata into its prompts; the allowlisted input above excludes fix-related metadata. Review the generated scenarios, test files and agent feedback in `$GEN_RUN/generated`.

The published [Django buggy-side repair script](scripts/candidates/fix_validate_swebench_django_tests.py) accepts the following arguments. The original task environment must be available; install the intended buggy checkout only in that dedicated environment:

```bash
conda run -n setup_django__django__3.0 python -m pip install --no-deps -e "$BUGGY"
python "$DATA_ROOT/scripts/candidates/fix_validate_swebench_django_tests.py" \
    --task-dir "$INPUT" \
    --generated-dir "$GEN_RUN/generated" \
    --out-dir "$GEN_RUN/buggy_validation" \
    --max-retries 2
```

The final test file from this new run must be frozen before fixed-version validation. Inspect the repair output and `summary.json` to identify the final file. Use the paired execution procedure in Section 6.1 with that exact file instead of the canonical archived suite, and report it separately. Do not use fixed-side feedback to improve a suite whose regression result will be reported as a pre-fix generation outcome.

## 7. Replay other real-project tasks

The remaining tasks use different repositories and runners. The Django-specific scripts in Section 6 are not a general-purpose runner for all 50 tasks.

### 7.1 Locate the task inputs and original execution evidence

For example, inspect a Matplotlib task:

```bash
export TASK_DIR="$DATA_ROOT/tasks/003_matplotlib__matplotlib-13980"
find "$TASK_DIR" -type f \( \
    -name '*metadata*.json' -o -name 'issue.md' -o \
    -name '*generated_test*.py' -o -name '*.diff' -o \
    -name '*.patch' -o -name 'execution.json' -o \
    -name 'result.json' -o -name 'junit.xml' \) -print
```

Use the task's metadata and validation evidence to identify the upstream repository URL, buggy commit, official patch or fixed commit, exact final generated test suite, project-specific environment, original test placement and runner command. When multiple repair artifacts exist, select the suite actually used during paired validation, not simply the first file named `generated_test.py`. Use a recorded hash, when available, to confirm the selection.

### 7.2 Generic paired-execution procedure

The following is a template for a pytest-based task with an available official production patch. Fill the variables from that task's records. If an exact fixed commit is recorded instead of a patch, check it out in the fixed worktree. For projects using another runner or special dependencies, use the recorded configuration instead of this template.

```bash
# Replace these placeholders with the selected task's recorded values.
export REPO_URL='https://github.com/OWNER/REPOSITORY.git'
export BASE_COMMIT='RECORDED_BASE_COMMIT'
export PATCH_FILE='/absolute/path/to/official_production_patch.diff'
export FINAL_TEST='/absolute/path/to/final_generated_test.py'
export TEST_REL='tests/testcopilot_generated/test_replay.py'
export TASK_ENV='RECREATED_TASK_ENVIRONMENT'

(
set -euo pipefail
test -f "$PATCH_FILE" && test -f "$FINAL_TEST"
RUN=$(mktemp -d "$WORK_ROOT/paired_replay.XXXXXX")
git clone "$REPO_URL" "$RUN/upstream"
git -C "$RUN/upstream" worktree add --detach "$RUN/buggy" "$BASE_COMMIT"
git -C "$RUN/upstream" worktree add --detach "$RUN/fixed" "$BASE_COMMIT"
git -C "$RUN/fixed" apply --check "$PATCH_FILE"
git -C "$RUN/fixed" apply "$PATCH_FILE"

for SIDE in buggy fixed; do
    REPO="$RUN/$SIDE"
    mkdir -p "$(dirname "$REPO/$TEST_REL")"
    cp "$FINAL_TEST" "$REPO/$TEST_REL"
    # Use the original project installation procedure if different.
    conda run -n "$TASK_ENV" python -m pip install --no-deps -e "$REPO"
    (
        cd "$REPO"
        set +e
        conda run -n "$TASK_ENV" python -m pytest -q -p no:cacheprovider \
            --junitxml="$RUN/${SIDE}.xml" "$TEST_REL" \
            > "$RUN/${SIDE}.log" 2>&1
        RC=$?
        set -e
        printf '%s\n' "$RC" > "$RUN/${SIDE}.exitcode"
    )
done
sha256sum "$RUN/buggy/$TEST_REL" "$RUN/fixed/$TEST_REL"
printf 'Replay artifacts: %s\n' "$RUN"
)
```

The template assumes the task is installable in editable mode and that pytest and all test dependencies are already present in the selected environment. Adapt it to the actual recorded runner and installation procedure. Never apply the developer test patch to construct the generation input. If the necessary base revision, production patch, environment or final test cannot be identified, record the replay as unavailable instead of guessing.

### 7.3 Archived batch utilities

The repository includes original research-server utilities, but these are not a verified portable one-command reproduction harness. The following two scripts support command-line help:

```bash
python "$DATA_ROOT/scripts/workspace/preflight_swebench50.py" --help
python "$DATA_ROOT/scripts/workspace/prepare_swebench_buggy_worktrees.py" --help
```

The preflight script expects a prepared task-input root with `metadata.json` and `issue.md` directly inside each task folder, rather than the nested artifact layout under `tasks/`. After reconstructing that input layout and configuring local checkout paths, use:

```bash
python "$DATA_ROOT/scripts/workspace/preflight_swebench50.py" \
    --tasks-root "$WORK_ROOT/prepared_tasks" \
    --output "$WORK_ROOT/preflight.csv"
```

The archived batch validators are available here:

- [validate_ready_generated_tests_50.py](scripts/candidates/validate_ready_generated_tests_50.py)
- [validate_46_repaired_tests.py](scripts/candidates/validate_46_repaired_tests.py)

These two validators use hard-coded original workspace paths and do not implement a `--help` interface. **Do not run them directly against an existing checkout.** They invoke `git reset --hard` and `git clean -fdx`, which can remove uncommitted or untracked files. To reuse them, first configure their task, output and validation paths, reconstruct any required compatibility shims and dependencies, and use only dedicated disposable source checkouts. Use Section 5 for the read-only verification of the published results, or Section 7.2 for a controlled task replay.

## 8. Strict regression validity criteria

A generated suite is classified as a strict valid regression when:

1. It executes using the appropriate project's test infrastructure.
2. It includes assertions that reflect the reported requirement.
3. At least one meaningful assertion failure or defect-specific unexpected exception exposes the reported defect on the buggy version. A defect-specific exception must be distinguished from an infrastructure or setup error.
4. The suite passes on the corresponding fixed version.
5. The buggy-side failure is not merely a syntax, import, dependency, collection or environment error.
6. The same final test file is used on both versions, without fixed-side repair.
7. The generated test does not modify production code or depend on the developer patch being visible to the generation agents.

Use both the runner logs and the recorded test results to distinguish defect-revealing failures or exceptions from infrastructure errors. Check the number of tests executed; an empty or skipped run is not evidence of a successful regression test. In editable-install workflows, verify that imports resolve to the intended checkout before each run.

## 9. Limitations and interpretation

- Nine tasks had generated suites but were not executed because required base-commit or patch metadata was unavailable in the prepared workspace. These comprise four Pydicom, four SQLFluff and one PyVista task.
- Four PVLib tasks (`pvlib__pvlib-python-1072`, `pvlib__pvlib-python-1154`, `pvlib__pvlib-python-1707`, `pvlib__pvlib-python-1854`) have no generated test artifact.
- Seventeen evaluated suites did not satisfy the strict regression criterion. They are distinct from the thirteen unvalidated tasks.
- The three Django cases were selected as replacements after observing validation outcomes; this selection should be considered when interpreting aggregate performance.
- Full upstream checkouts, binary Conda environments, API credentials and all intermediate experimental workspaces are intentionally not distributed in the compact archive. Exact dependency versions and missing execution evidence may require additional artifacts from the maintainer.
- The aggregate CSV/JSON and task membership can be verified without running the experiments. The published files do not establish a complete initial candidate-selection log or a matched baseline evaluation on the final cohort. End-to-end replay and fresh generation are distinct tasks; the latter may vary with model behavior and API availability.

For redistribution, retain the applicable upstream project and dataset license notices. Review historical scripts, raw outputs and dependency snapshots for private paths or credentials before public release.
