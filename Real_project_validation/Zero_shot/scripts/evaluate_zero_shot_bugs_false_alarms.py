# evaluate_zero_shot_bugs_false_alarms.py

import ast
import csv
import re
import sys
import argparse
import tempfile
import subprocess
from pathlib import Path
from typing import Optional, List, Dict, Any

import pandas as pd


# ============================================================
# Dataset configuration
# ============================================================

DATASET_CONFIGS = {
    "embpp": {
        "path_arg": "embpp_path",
        "requirement_candidates": [
            "functional_requirement",
            "Functional_Requirement",
            "Functional Requirement",
        ],
        "signature_candidates": [
            "Function signature",
            "Function_Signature",
            "Method_Signature",
            "Method Signature",
        ],
        "code_candidates": [
            "code",
            "Code",
            "Correct_Code",
            "correct_code",
        ],
        "id_candidates": [],
    },
    "humaneval": {
        "path_arg": "humaneval_path",
        "requirement_candidates": [
            "functional_requirement ",
            "functional_requirement",
            "Functional_Requirement",
            "Functional Requirement",
        ],
        "signature_candidates": [
            "Function signature",
            "Function_Signature",
            "Method_Signature",
            "Method Signature",
        ],
        "code_candidates": [
            "code",
            "Code",
            "Correct_Code",
            "correct_code",
        ],
        "id_candidates": [],
    },
    "leetcode": {
        "path_arg": "leetcode_path",
        "requirement_candidates": [
            "Functional_Requirement",
            "functional_requirement",
            "Functional Requirement",
        ],
        "signature_candidates": [
            "Method_Signature",
            "Function signature",
            "Function_Signature",
            "Method Signature",
        ],
        "code_candidates": [
            "Correct_Code",
            "correct_code",
            "code",
            "Code",
        ],
        "id_candidates": [
            "Dataset_ID",
            "Task_ID",
            "Problem_ID",
            "id",
            "ID",
        ],
    },
}


# ============================================================
# Safe CSV writing
# ============================================================

def safe_to_csv(df: pd.DataFrame, path: Path) -> None:
    """
    Save CSV safely even when cells contain quotes, commas, backslashes,
    newlines, or generated Python code.
    """
    df.to_csv(
        path,
        index=False,
        quoting=csv.QUOTE_ALL,
        escapechar="\\",
        lineterminator="\n",
    )


# ============================================================
# File reading and column handling
# ============================================================

def read_dataset(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)

    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path)

    raise ValueError(f"Unsupported file type: {suffix}")


def resolve_column(
    df: pd.DataFrame,
    candidates: List[str],
    required: bool = True,
) -> Optional[str]:
    """
    Resolve column names with exact and whitespace-insensitive matching.
    """
    columns = list(df.columns)

    for candidate in candidates:
        if candidate in columns:
            return candidate

    normalized = {str(col).strip().lower(): col for col in columns}

    for candidate in candidates:
        key = str(candidate).strip().lower()
        if key in normalized:
            return normalized[key]

    if required:
        raise ValueError(
            f"Could not find required column from candidates: {candidates}\n"
            f"Available columns: {columns}"
        )

    return None


def normalize_text(x: Any) -> str:
    return re.sub(r"\s+", " ", str(x).strip())


def extract_python_code(text: Any) -> str:
    """
    Extract Python code from markdown fences if present.
    """
    if not isinstance(text, str):
        return ""

    match = re.search(
        r"```(?:python)?\s*(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if match:
        return match.group(1).strip()

    return text.strip()


# ============================================================
# Pytest execution
# ============================================================

def run_pytest(workdir: str, timeout: int) -> Dict[str, Any]:
    """
    Run pytest in a temporary directory.
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--tb=short"],
            cwd=workdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )

        return {
            "returncode": proc.returncode,
            "passed": proc.returncode == 0,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "timeout": False,
        }

    except subprocess.TimeoutExpired as e:
        return {
            "returncode": -999,
            "passed": False,
            "stdout": e.stdout if isinstance(e.stdout, str) else "",
            "stderr": e.stderr if isinstance(e.stderr, str) else "",
            "timeout": True,
        }


# ============================================================
# Simple AST mutation engine
# ============================================================

class SingleMutationTransformer(ast.NodeTransformer):
    """
    Generates one mutation at a selected mutation index.
    Operators covered:
    - comparison operators
    - arithmetic operators
    - boolean operators
    - integer constants
    - boolean constants
    """

    def __init__(self, target_index: int):
        super().__init__()
        self.target_index = target_index
        self.current_index = -1
        self.mutated = False
        self.mutation_name = ""

    def should_mutate(self) -> bool:
        self.current_index += 1
        return self.current_index == self.target_index and not self.mutated

    def visit_Compare(self, node: ast.Compare):
        self.generic_visit(node)

        if not node.ops:
            return node

        op = node.ops[0]

        replacements = {
            ast.Lt: ast.LtE,
            ast.LtE: ast.Lt,
            ast.Gt: ast.GtE,
            ast.GtE: ast.Gt,
            ast.Eq: ast.NotEq,
            ast.NotEq: ast.Eq,
            ast.Is: ast.IsNot,
            ast.IsNot: ast.Is,
        }

        for old_type, new_type in replacements.items():
            if isinstance(op, old_type):
                if self.should_mutate():
                    node.ops[0] = new_type()
                    self.mutated = True
                    self.mutation_name = (
                        f"Compare_{old_type.__name__}_to_{new_type.__name__}"
                    )
                break

        return node

    def visit_BinOp(self, node: ast.BinOp):
        self.generic_visit(node)

        replacements = {
            ast.Add: ast.Sub,
            ast.Sub: ast.Add,
            ast.Mult: ast.FloorDiv,
            ast.FloorDiv: ast.Mult,
            ast.Div: ast.Mult,
            ast.Mod: ast.Add,
        }

        for old_type, new_type in replacements.items():
            if isinstance(node.op, old_type):
                if self.should_mutate():
                    node.op = new_type()
                    self.mutated = True
                    self.mutation_name = (
                        f"BinOp_{old_type.__name__}_to_{new_type.__name__}"
                    )
                break

        return node

    def visit_BoolOp(self, node: ast.BoolOp):
        self.generic_visit(node)

        if isinstance(node.op, ast.And):
            if self.should_mutate():
                node.op = ast.Or()
                self.mutated = True
                self.mutation_name = "BoolOp_And_to_Or"

        elif isinstance(node.op, ast.Or):
            if self.should_mutate():
                node.op = ast.And()
                self.mutated = True
                self.mutation_name = "BoolOp_Or_to_And"

        return node

    def visit_Constant(self, node: ast.Constant):
        self.generic_visit(node)

        if isinstance(node.value, bool):
            if self.should_mutate():
                node.value = not node.value
                self.mutated = True
                self.mutation_name = "Constant_bool_flip"
            return node

        if isinstance(node.value, int) and not isinstance(node.value, bool):
            if self.should_mutate():
                node.value = node.value + 1
                self.mutated = True
                self.mutation_name = "Constant_int_plus_one"
            return node

        return node


def generate_mutants(code: str, max_mutants: int) -> List[Dict[str, Any]]:
    """
    Generate up to max_mutants mutants from reference code.
    """
    mutants = []
    seen = set()

    try:
        ast.parse(code)
    except SyntaxError:
        return mutants

    for target_index in range(1000):
        if len(mutants) >= max_mutants:
            break

        try:
            tree = ast.parse(code)

            transformer = SingleMutationTransformer(target_index)
            mutant_tree = transformer.visit(tree)
            ast.fix_missing_locations(mutant_tree)

            if not transformer.mutated:
                continue

            mutant_code = ast.unparse(mutant_tree).strip()

            if mutant_code == code.strip():
                continue

            if mutant_code in seen:
                continue

            seen.add(mutant_code)

            mutants.append(
                {
                    "mutant_id": len(mutants) + 1,
                    "mutation_name": transformer.mutation_name,
                    "mutant_code": mutant_code,
                }
            )

        except Exception:
            continue

    return mutants


# ============================================================
# Original dataset mapping
# ============================================================

def build_original_maps(args) -> Dict[str, Dict[str, Any]]:
    """
    Load original datasets and keep reference code only for evaluation.
    This code is not sent to the LLM.
    """
    original_maps = {}

    for dataset_key, cfg in DATASET_CONFIGS.items():
        path = getattr(args, cfg["path_arg"])
        df = read_dataset(path).copy()

        requirement_col = resolve_column(
            df,
            cfg["requirement_candidates"],
            required=True,
        )

        signature_col = resolve_column(
            df,
            cfg["signature_candidates"],
            required=True,
        )

        code_col = resolve_column(
            df,
            cfg["code_candidates"],
            required=True,
        )

        id_col = resolve_column(
            df,
            cfg["id_candidates"],
            required=False,
        ) if cfg["id_candidates"] else None

        if id_col is not None:
            df["Eval_Task_ID"] = df[id_col].astype(str)
        else:
            df["Eval_Task_ID"] = [f"{dataset_key}_{i + 1}" for i in range(len(df))]

        df["Norm_Requirement"] = df[requirement_col].apply(normalize_text)

        original_maps[dataset_key] = {
            "df": df,
            "requirement_col": requirement_col,
            "signature_col": signature_col,
            "code_col": code_col,
            "id_col": id_col,
        }

        print(f"\nLoaded original dataset: {dataset_key}")
        print(f"  Path: {path}")
        print(f"  Requirement column: {requirement_col}")
        print(f"  Signature column: {signature_col}")
        print(f"  Code column used only for evaluation: {code_col}")
        print(f"  ID column: {id_col}")

    return original_maps


def find_reference_code(
    original_maps: Dict[str, Dict[str, Any]],
    dataset: str,
    task_id: str,
    requirement: str,
) -> Optional[str]:
    """
    Find reference/correct code for evaluation.
    Matching order:
    1. Task_ID
    2. Normalized functional requirement
    """
    dataset_key = str(dataset).strip().lower()

    if dataset_key not in original_maps:
        return None

    obj = original_maps[dataset_key]
    df = obj["df"]
    code_col = obj["code_col"]

    task_id = str(task_id)

    match = df[df["Eval_Task_ID"].astype(str) == task_id]
    if len(match) > 0:
        return str(match.iloc[0][code_col])

    norm_req = normalize_text(requirement)
    match = df[df["Norm_Requirement"] == norm_req]
    if len(match) > 0:
        return str(match.iloc[0][code_col])

    return None


# ============================================================
# Test file writing
# ============================================================

def write_test_files(workdir: str, test_codes: List[str]) -> None:
    """
    Write each candidate generation as a separate pytest file.
    """
    for i, code in enumerate(test_codes, start=1):
        code = extract_python_code(code)

        with open(
            Path(workdir) / f"test_candidate_{i}.py",
            "w",
            encoding="utf-8",
        ) as f:
            f.write(code)
            f.write("\n")


# ============================================================
# Evaluation for one requirement
# ============================================================

def evaluate_requirement_combined(
    dataset: str,
    task_id: str,
    reference_code: str,
    candidate_tests: List[str],
    max_mutants: int,
    timeout: int,
) -> Dict[str, Any]:
    """
    Combine all candidates for one requirement and evaluate them together.

    False alarm:
        Generated tests fail on correct/reference implementation.

    Bug detected:
        Generated tests pass on reference implementation and kill at least one mutant.
    """

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        solution_path = tmp_path / "solution.py"

        with open(solution_path, "w", encoding="utf-8") as f:
            f.write(reference_code)
            f.write("\n")

        write_test_files(tmp, candidate_tests)

        correct_result = run_pytest(tmp, timeout=timeout)

        false_alarm = not correct_result["passed"]

        result = {
            "Dataset": dataset,
            "Task_ID": task_id,
            "Num_Candidates_Combined": len(candidate_tests),
            "Correct_Status": "PASS" if correct_result["passed"] else "FAIL",
            "False_Alarm": int(false_alarm),
            "False_Alarm_Reason": (
                "timeout"
                if correct_result["timeout"]
                else "pytest_failed_on_reference"
                if false_alarm
                else ""
            ),
            "Generated_Mutants": 0,
            "Killed_Mutants": 0,
            "Bug_Detected": 0,
            "Mutation_Score": 0.0,
            "Correct_Stdout": correct_result["stdout"][:2000],
            "Correct_Stderr": correct_result["stderr"][:2000],
        }

        if false_alarm:
            return result

        mutants = generate_mutants(reference_code, max_mutants=max_mutants)

        result["Generated_Mutants"] = len(mutants)

        killed = 0

        for mutant in mutants:
            with open(solution_path, "w", encoding="utf-8") as f:
                f.write(mutant["mutant_code"])
                f.write("\n")

            mutant_result = run_pytest(tmp, timeout=timeout)

            if not mutant_result["passed"]:
                killed += 1

        result["Killed_Mutants"] = killed
        result["Bug_Detected"] = int(killed > 0)

        if len(mutants) > 0:
            result["Mutation_Score"] = round(killed / len(mutants) * 100, 2)
        else:
            result["Mutation_Score"] = 0.0

        return result


# ============================================================
# Main evaluation
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate strict equal-budget zero-shot generated tests "
            "for false alarms and mutation-based bug detection."
        )
    )

    parser.add_argument(
        "--generated-csv",
        required=True,
        help="Path to combined_strict_zero_shot_50.csv.",
    )

    parser.add_argument(
        "--embpp-path",
        default="EMBPPZero.xlsx",
        help="Path to EMBPPZero.xlsx.",
    )

    parser.add_argument(
        "--humaneval-path",
        default="HumanEvaluZero.xlsx",
        help="Path to HumanEvaluZero.xlsx.",
    )

    parser.add_argument(
        "--leetcode-path",
        default="leetcode_dataset.csv",
        help="Path to leetcode_dataset.csv.",
    )

    parser.add_argument(
        "--output-dir",
        default="strict_zero_shot_50_eval",
        help="Directory to save evaluation results.",
    )

    parser.add_argument(
        "--max-mutants",
        type=int,
        default=20,
        help="Maximum mutants generated per requirement.",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=10,
        help="Pytest timeout in seconds.",
    )

    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    generated_df = pd.read_csv(args.generated_csv)

    required_columns = [
        "Dataset",
        "Task_ID",
        "Functional_Requirement",
        "Generated_Tests",
    ]

    for col in required_columns:
        if col not in generated_df.columns:
            raise ValueError(
                f"Missing column in generated CSV: {col}\n"
                f"Available columns: {list(generated_df.columns)}"
            )

    original_maps = build_original_maps(args)

    rows = []

    grouped = generated_df.groupby(["Dataset", "Task_ID"], dropna=False)

    for (dataset, task_id), group in grouped:
        dataset_key = str(dataset).strip().lower()
        task_id_str = str(task_id)
        requirement = str(group.iloc[0]["Functional_Requirement"])

        candidate_tests = [
            str(x)
            for x in group["Generated_Tests"].tolist()
            if isinstance(x, str) and str(x).strip()
        ]

        print(
            f"Evaluating {dataset_key} / {task_id_str} "
            f"with {len(candidate_tests)} candidates..."
        )

        if not candidate_tests:
            rows.append(
                {
                    "Dataset": dataset_key,
                    "Task_ID": task_id_str,
                    "Num_Candidates_Combined": 0,
                    "Correct_Status": "NO_TESTS",
                    "False_Alarm": 1,
                    "False_Alarm_Reason": "no_generated_tests",
                    "Generated_Mutants": 0,
                    "Killed_Mutants": 0,
                    "Bug_Detected": 0,
                    "Mutation_Score": 0.0,
                    "Correct_Stdout": "",
                    "Correct_Stderr": "",
                    "Error": "No generated tests available.",
                }
            )
            continue

        reference_code = find_reference_code(
            original_maps=original_maps,
            dataset=dataset_key,
            task_id=task_id_str,
            requirement=requirement,
        )

        if reference_code is None or not str(reference_code).strip():
            rows.append(
                {
                    "Dataset": dataset_key,
                    "Task_ID": task_id_str,
                    "Num_Candidates_Combined": len(candidate_tests),
                    "Correct_Status": "REFERENCE_NOT_FOUND",
                    "False_Alarm": 0,
                    "False_Alarm_Reason": "",
                    "Generated_Mutants": 0,
                    "Killed_Mutants": 0,
                    "Bug_Detected": 0,
                    "Mutation_Score": 0.0,
                    "Correct_Stdout": "",
                    "Correct_Stderr": "",
                    "Error": "Reference code not found in original dataset.",
                }
            )
            continue

        try:
            result = evaluate_requirement_combined(
                dataset=dataset_key,
                task_id=task_id_str,
                reference_code=reference_code,
                candidate_tests=candidate_tests,
                max_mutants=args.max_mutants,
                timeout=args.timeout,
            )

            result["Error"] = ""
            rows.append(result)

        except Exception as e:
            rows.append(
                {
                    "Dataset": dataset_key,
                    "Task_ID": task_id_str,
                    "Num_Candidates_Combined": len(candidate_tests),
                    "Correct_Status": "EVALUATION_ERROR",
                    "False_Alarm": 0,
                    "False_Alarm_Reason": "",
                    "Generated_Mutants": 0,
                    "Killed_Mutants": 0,
                    "Bug_Detected": 0,
                    "Mutation_Score": 0.0,
                    "Correct_Stdout": "",
                    "Correct_Stderr": "",
                    "Error": str(e),
                }
            )

    results_df = pd.DataFrame(rows)

    detailed_path = Path(args.output_dir) / "zero_shot_50_eval_detailed.csv"
    safe_to_csv(results_df, detailed_path)

    summary = (
        results_df
        .groupby("Dataset")
        .agg(
            Requirements=("Task_ID", "count"),
            Correct_Pass=("Correct_Status", lambda x: int((x == "PASS").sum())),
            False_Alarms=("False_Alarm", "sum"),
            Generated_Mutants=("Generated_Mutants", "sum"),
            Killed_Mutants=("Killed_Mutants", "sum"),
            Requirements_With_Bug_Detected=("Bug_Detected", "sum"),
            Avg_Mutation_Score=("Mutation_Score", "mean"),
        )
        .reset_index()
    )

    overall = pd.DataFrame(
        [
            {
                "Dataset": "overall",
                "Requirements": len(results_df),
                "Correct_Pass": int((results_df["Correct_Status"] == "PASS").sum()),
                "False_Alarms": int(results_df["False_Alarm"].sum()),
                "Generated_Mutants": int(results_df["Generated_Mutants"].sum()),
                "Killed_Mutants": int(results_df["Killed_Mutants"].sum()),
                "Requirements_With_Bug_Detected": int(results_df["Bug_Detected"].sum()),
                "Avg_Mutation_Score": round(results_df["Mutation_Score"].mean(), 2),
            }
        ]
    )

    summary = pd.concat([summary, overall], ignore_index=True)

    summary_path = Path(args.output_dir) / "zero_shot_50_eval_summary.csv"
    safe_to_csv(summary, summary_path)

    print("\nEvaluation summary:")
    print(summary.to_string(index=False))

    print(f"\nSaved detailed results to: {detailed_path}")
    print(f"Saved summary to: {summary_path}")


if __name__ == "__main__":
    main()