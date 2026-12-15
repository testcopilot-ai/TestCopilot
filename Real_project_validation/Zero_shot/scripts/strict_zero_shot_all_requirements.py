# resume_strict_zero_shot_all_requirements.py

import os
import re
import csv
import time
import argparse
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import pandas as pd
from openai import OpenAI


# ============================================================
# Dataset-specific settings
# ============================================================

DATASET_CONFIGS = {
    "embpp": {
        "default_path": "EMBPPZero.xlsx",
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
        "id_candidates": [],
    },
    "humaneval": {
        "default_path": "HumanEvaluZero.xlsx",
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
        "id_candidates": [],
    },
    "leetcode": {
        "default_path": "leetcode_dataset.csv",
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
# Safe CSV helpers
# ============================================================

def safe_to_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path,
        index=False,
        quoting=csv.QUOTE_ALL,
        escapechar="\\",
        lineterminator="\n",
    )


def safe_read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, escapechar="\\")


# ============================================================
# File reading and column resolution
# ============================================================

def read_dataset(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)

    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path)

    raise ValueError(f"Unsupported file format: {suffix}")


def resolve_column(
    df: pd.DataFrame,
    candidates: List[str],
    required: bool = True,
) -> Optional[str]:
    columns = list(df.columns)

    for candidate in candidates:
        if candidate in columns:
            return candidate

    normalized_map = {str(col).strip().lower(): col for col in columns}

    for candidate in candidates:
        key = str(candidate).strip().lower()
        if key in normalized_map:
            return normalized_map[key]

    if required:
        raise ValueError(
            f"Could not find required column from candidates: {candidates}\n"
            f"Available columns: {columns}"
        )

    return None


# ============================================================
# Signature utilities
# ============================================================

def clean_signature(signature: str) -> str:
    if not isinstance(signature, str):
        return ""

    signature = signature.strip()

    match = re.search(
        r"def\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*(?:->\s*[^:]+)?\s*:",
        signature,
        flags=re.DOTALL,
    )

    if match:
        return match.group(0).strip()

    return signature


def extract_function_name(signature: str) -> Optional[str]:
    if not isinstance(signature, str):
        return None

    match = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", signature)
    if match:
        return match.group(1)

    match = re.search(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(", signature)
    if match:
        return match.group(1)

    return None


def has_self_parameter(signature: str) -> bool:
    if not isinstance(signature, str):
        return False

    return bool(re.search(r"def\s+\w+\s*\(\s*self\s*(,|\))", signature))


# ============================================================
# Strict zero-shot prompt
# ============================================================

def build_zero_shot_prompt(functional_requirement: str, method_signature: str) -> str:
    """
    Strict zero-shot prompt.

    The LLM receives only:
    1. Functional requirement
    2. Method signature

    No implementation code is passed.
    """

    if has_self_parameter(method_signature):
        import_rule = (
            "The method signature contains `self`. "
            "Generate pytest tests by importing `Solution` from `solution.py`, "
            "creating an instance of `Solution`, and calling the target method through that instance."
        )
    else:
        import_rule = (
            "Generate pytest tests by importing the target function directly from `solution.py`."
        )

    prompt = f"""
You are a software testing assistant.

Generate Python pytest unit tests using only the two inputs below.

Functional Requirement:
{functional_requirement}

Method Signature:
{method_signature}

Rules:
1. Use only the functional requirement and method signature.
2. Do not use implementation code.
3. Do not use reference code, ground-truth code, hidden tests, benchmark tests, patches, scenarios, agent feedback, or execution feedback.
4. Do not assume behavior that is not supported by the functional requirement.
5. Generate executable pytest tests.
6. Use concrete inputs and expected outputs.
7. Include meaningful assertions.
8. Prefer pytest.mark.parametrize when suitable.
9. Do not modify the function under test.
10. {import_rule}
11. Output only executable Python code.
12. Do not include explanations outside the code.

Return only one Python pytest file.
""".strip()

    return prompt


def extract_python_code(text: str) -> str:
    if not isinstance(text, str):
        return ""

    match = re.search(
        r"```(?:python)?\s*(.*?)```",
        text,
        re.DOTALL | re.IGNORECASE,
    )

    if match:
        return match.group(1).strip()

    return text.strip()


# ============================================================
# Leakage prevention
# ============================================================

def keep_only_allowed_columns(
    df: pd.DataFrame,
    requirement_col: str,
    signature_col: str,
    id_col: Optional[str],
) -> pd.DataFrame:
    """
    Removes implementation-related columns before prompt construction.
    Only requirement, signature, and optional ID remain.
    """
    allowed_cols = [requirement_col, signature_col]

    if id_col is not None and id_col in df.columns:
        allowed_cols.append(id_col)

    return df[allowed_cols].copy()


def prompt_leakage_check(prompt: str) -> None:
    """
    Safer leakage check.

    Do not block generic words like 'code:' or 'Code:' because many functional
    requirements naturally contain those words. Only block explicit implementation
    column headers if they appear as standalone headers.
    """
    forbidden_patterns = [
        r"(?im)^\s*Correct_Code\s*:",
        r"(?im)^\s*correct_code\s*:",
        r"(?im)^\s*Reference_Code\s*:",
        r"(?im)^\s*reference_code\s*:",
        r"(?im)^\s*Solution_Code\s*:",
        r"(?im)^\s*solution_code\s*:",
        r"(?im)^\s*Ground_Truth_Code\s*:",
        r"(?im)^\s*ground_truth_code\s*:",
        r"(?im)^\s*Reference Implementation\s*:",
        r"(?im)^\s*Ground Truth Code\s*:",
    ]

    for pattern in forbidden_patterns:
        if re.search(pattern, prompt):
            raise ValueError(
                f"Potential code leakage detected in prompt by pattern: {pattern}"
            )


# ============================================================
# Dataset row selection
# ============================================================

def select_requirements(
    df: pd.DataFrame,
    limit: int,
    selection: str,
    seed: int,
    start_index: int,
) -> pd.DataFrame:
    """
    If limit <= 0, use all rows.
    start_index is zero-based and is applied after selecting rows.
    """
    if limit <= 0:
        selected = df.reset_index(drop=True)
    else:
        if len(df) < limit:
            raise ValueError(f"Dataset has only {len(df)} rows, but {limit} are required.")

        if selection == "first":
            selected = df.head(limit).reset_index(drop=True)
        elif selection == "random":
            selected = df.sample(n=limit, random_state=seed).reset_index(drop=True)
        else:
            raise ValueError("selection must be either 'first' or 'random'.")

    if start_index > 0:
        selected = selected.iloc[start_index:].reset_index(drop=True)

    return selected


# ============================================================
# LLM call with token usage
# ============================================================

def call_llm(
    client: OpenAI,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    retries: int = 3,
    sleep_seconds: int = 5,
) -> Dict[str, Any]:

    last_error = None

    for attempt in range(1, retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You generate pytest unit tests. "
                            "Use only the provided functional requirement and method signature. "
                            "Never use implementation code, reference code, hidden tests, scenarios, "
                            "agent feedback, or execution feedback."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
            )

            usage = response.usage
            content = response.choices[0].message.content or ""

            return {
                "content": content,
                "prompt_tokens": usage.prompt_tokens if usage else 0,
                "completion_tokens": usage.completion_tokens if usage else 0,
                "total_tokens": usage.total_tokens if usage else 0,
            }

        except Exception as e:
            last_error = e
            print(f"[Retry {attempt}/{retries}] API call failed: {e}")
            time.sleep(sleep_seconds)

    raise RuntimeError(f"API call failed after {retries} retries: {last_error}")


# ============================================================
# Resume helpers
# ============================================================

def output_file_for_dataset(output_dir: str, dataset_key: str) -> Path:
    return Path(output_dir) / f"{dataset_key}_strict_zero_shot_all.csv"


def load_existing_output(output_path: Path) -> pd.DataFrame:
    if output_path.exists():
        try:
            df = safe_read_csv(output_path)
            print(f"[RESUME] Loaded existing output: {output_path}")
            print(f"[RESUME] Existing rows: {len(df)}")
            return df
        except Exception as e:
            print(f"[WARN] Could not read existing output {output_path}: {e}")
            print("[WARN] Starting with empty existing output.")

    return pd.DataFrame()


def completed_candidate_keys(existing_df: pd.DataFrame) -> set[Tuple[str, int]]:
    """
    Return completed (Task_ID, Candidate_ID) pairs.
    Only rows with no Error and non-empty Generated_Tests are treated as complete.
    """
    keys = set()

    if existing_df.empty:
        return keys

    required_cols = {"Task_ID", "Candidate_ID", "Generated_Tests"}
    if not required_cols.issubset(set(existing_df.columns)):
        return keys

    for _, row in existing_df.iterrows():
        task_id = str(row.get("Task_ID", "")).strip()

        try:
            candidate_id = int(row.get("Candidate_ID", 0))
        except Exception:
            continue

        generated = str(row.get("Generated_Tests", "")).strip()
        error = str(row.get("Error", "")).strip() if "Error" in existing_df.columns else ""

        if task_id and candidate_id > 0 and generated and not error:
            keys.add((task_id, candidate_id))

    return keys


def save_combined_outputs(output_dir: str) -> None:
    """
    Combine whichever dataset output files exist.
    This allows you to finish LeetCode only and still generate a combined CSV.
    """
    frames = []

    for dataset_key in ["embpp", "humaneval", "leetcode"]:
        path = output_file_for_dataset(output_dir, dataset_key)
        if path.exists():
            try:
                frames.append(safe_read_csv(path))
                print(f"[COMBINE] Included: {path}")
            except Exception as e:
                print(f"[WARN] Could not include {path}: {e}")

    if not frames:
        print("[COMBINE] No dataset output files found.")
        return

    combined_df = pd.concat(frames, ignore_index=True)

    combined_path = Path(output_dir) / "combined_strict_zero_shot_all.csv"
    safe_to_csv(combined_df, combined_path)

    save_token_summary(combined_df, output_dir)

    print(f"[COMBINE] Saved combined output: {combined_path}")


# ============================================================
# Process one dataset
# ============================================================

def process_dataset(
    dataset_key: str,
    dataset_path: str,
    output_dir: str,
    client: OpenAI,
    model: str,
    temperature: float,
    max_tokens: int,
    num_candidates: int,
    limit: int,
    selection: str,
    seed: int,
    start_index: int,
    resume: bool,
) -> pd.DataFrame:

    config = DATASET_CONFIGS[dataset_key]
    output_path = output_file_for_dataset(output_dir, dataset_key)

    print("\n" + "=" * 80)
    print(f"Processing dataset: {dataset_key}")
    print(f"File: {dataset_path}")
    print(f"Output: {output_path}")
    print("=" * 80)

    existing_df = load_existing_output(output_path) if resume else pd.DataFrame()
    done_keys = completed_candidate_keys(existing_df)

    if resume:
        print(f"[RESUME] Completed candidate pairs: {len(done_keys)}")

    df_raw = read_dataset(dataset_path)

    requirement_col = resolve_column(
        df_raw,
        config["requirement_candidates"],
        required=True,
    )

    signature_col = resolve_column(
        df_raw,
        config["signature_candidates"],
        required=True,
    )

    id_col = resolve_column(
        df_raw,
        config["id_candidates"],
        required=False,
    ) if config["id_candidates"] else None

    print(f"Requirement column used: {requirement_col}")
    print(f"Signature column used: {signature_col}")
    print(f"ID column used: {id_col}")
    print(f"Total rows in dataset: {len(df_raw)}")

    df_allowed = keep_only_allowed_columns(
        df=df_raw,
        requirement_col=requirement_col,
        signature_col=signature_col,
        id_col=id_col,
    )

    df_selected = select_requirements(
        df=df_allowed,
        limit=limit,
        selection=selection,
        seed=seed,
        start_index=start_index,
    )

    print(f"Rows selected for generation in this run: {len(df_selected)}")

    output_rows = []
    if not existing_df.empty:
        output_rows.extend(existing_df.to_dict("records"))

    processed_since_save = 0

    for row_idx, row in df_selected.iterrows():
        functional_requirement = str(row[requirement_col]).strip()
        raw_signature = str(row[signature_col]).strip()
        method_signature = clean_signature(raw_signature)
        function_name = extract_function_name(method_signature)

        if id_col is not None and id_col in row:
            task_id = str(row[id_col])
        else:
            # If start_index is used, preserve original row numbering approximately.
            task_id = f"{dataset_key}_{start_index + row_idx + 1}"

        print(
            f"[{dataset_key}] row={start_index + row_idx + 1} "
            f"Task_ID={task_id} | Function={function_name}"
        )

        prompt = build_zero_shot_prompt(
            functional_requirement=functional_requirement,
            method_signature=method_signature,
        )

        prompt_leakage_check(prompt)

        for candidate_id in range(1, num_candidates + 1):
            key = (str(task_id), int(candidate_id))

            if resume and key in done_keys:
                print(f"  [SKIP] Task_ID={task_id}, Candidate={candidate_id} already completed.")
                continue

            print(f"  [GEN] Task_ID={task_id}, Candidate={candidate_id}/{num_candidates}")

            try:
                llm_result = call_llm(
                    client=client,
                    model=model,
                    prompt=prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

                raw_output = llm_result["content"]
                generated_tests = extract_python_code(raw_output)

                output_rows.append(
                    {
                        "Dataset": dataset_key,
                        "Task_ID": task_id,
                        "Selected_Row_Index": start_index + row_idx + 1,
                        "Candidate_ID": candidate_id,
                        "Function_Name": function_name,
                        "Functional_Requirement": functional_requirement,
                        "Method_Signature": method_signature,
                        "Prompt_Sent_To_LLM": prompt,
                        "Generated_Tests_Raw": raw_output,
                        "Generated_Tests": generated_tests,
                        "Model": model,
                        "Temperature": temperature,
                        "Max_Tokens_Setting": max_tokens,
                        "Prompt_Tokens": llm_result["prompt_tokens"],
                        "Completion_Tokens": llm_result["completion_tokens"],
                        "Total_Tokens": llm_result["total_tokens"],
                        "Generation_Setting": "Strict Equal-Budget Zero-Shot",
                        "Input_Used": "Functional Requirement + Method Signature only",
                        "Uses_Code": False,
                        "Uses_Correct_Code": False,
                        "Uses_Reference_Code": False,
                        "Uses_Ground_Truth_Code": False,
                        "Uses_Hidden_Tests": False,
                        "Uses_Scenarios": False,
                        "Uses_Agent_Feedback": False,
                        "Uses_Execution_Feedback": False,
                        "Error": "",
                    }
                )

                done_keys.add(key)

            except Exception as e:
                output_rows.append(
                    {
                        "Dataset": dataset_key,
                        "Task_ID": task_id,
                        "Selected_Row_Index": start_index + row_idx + 1,
                        "Candidate_ID": candidate_id,
                        "Function_Name": function_name,
                        "Functional_Requirement": functional_requirement,
                        "Method_Signature": method_signature,
                        "Prompt_Sent_To_LLM": prompt,
                        "Generated_Tests_Raw": "",
                        "Generated_Tests": "",
                        "Model": model,
                        "Temperature": temperature,
                        "Max_Tokens_Setting": max_tokens,
                        "Prompt_Tokens": 0,
                        "Completion_Tokens": 0,
                        "Total_Tokens": 0,
                        "Generation_Setting": "Strict Equal-Budget Zero-Shot",
                        "Input_Used": "Functional Requirement + Method Signature only",
                        "Uses_Code": False,
                        "Uses_Correct_Code": False,
                        "Uses_Reference_Code": False,
                        "Uses_Ground_Truth_Code": False,
                        "Uses_Hidden_Tests": False,
                        "Uses_Scenarios": False,
                        "Uses_Agent_Feedback": False,
                        "Uses_Execution_Feedback": False,
                        "Error": str(e),
                    }
                )

            processed_since_save += 1

            if processed_since_save >= 5:
                result_df = pd.DataFrame(output_rows)
                safe_to_csv(result_df, output_path)
                print(f"  [SAVE] Progress saved to {output_path}")
                processed_since_save = 0

    result_df = pd.DataFrame(output_rows)
    safe_to_csv(result_df, output_path)

    print(f"[DONE] Saved dataset output: {output_path}")

    return result_df


# ============================================================
# Token summary
# ============================================================

def save_token_summary(all_results: pd.DataFrame, output_dir: str) -> None:
    if all_results.empty:
        print("[WARN] No results for token summary.")
        return

    summary = (
        all_results
        .groupby("Dataset")
        .agg(
            Requirements=("Task_ID", "nunique"),
            Generations=("Candidate_ID", "count"),
            Total_Prompt_Tokens=("Prompt_Tokens", "sum"),
            Total_Completion_Tokens=("Completion_Tokens", "sum"),
            Total_Tokens=("Total_Tokens", "sum"),
            Avg_Tokens_Per_Generation=("Total_Tokens", "mean"),
        )
        .reset_index()
    )

    overall = pd.DataFrame(
        [
            {
                "Dataset": "overall",
                "Requirements": all_results["Task_ID"].nunique(),
                "Generations": len(all_results),
                "Total_Prompt_Tokens": all_results["Prompt_Tokens"].sum(),
                "Total_Completion_Tokens": all_results["Completion_Tokens"].sum(),
                "Total_Tokens": all_results["Total_Tokens"].sum(),
                "Avg_Tokens_Per_Generation": all_results["Total_Tokens"].mean(),
            }
        ]
    )

    summary = pd.concat([summary, overall], ignore_index=True)

    summary_path = Path(output_dir) / "strict_zero_shot_all_token_summary.csv"
    safe_to_csv(summary, summary_path)

    print("\nToken summary:")
    print(summary.to_string(index=False))
    print(f"\nSaved token summary: {summary_path}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Resume strict equal-budget zero-shot test generation. "
            "The LLM receives only functional requirement and method signature."
        )
    )

    parser.add_argument(
        "--dataset",
        choices=["embpp", "humaneval", "leetcode", "all"],
        default="leetcode",
        help="Dataset to process. Use leetcode to resume only the unfinished third dataset.",
    )

    parser.add_argument("--embpp-path", default="EMBPPZero.xlsx")
    parser.add_argument("--humaneval-path", default="HumanEvaluZero.xlsx")
    parser.add_argument("--leetcode-path", default="leetcode_dataset.csv")

    parser.add_argument(
        "--output-dir",
        default="strict_zero_shot_all_outputs",
        help="Output directory containing previous partial results.",
    )

    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    parser.add_argument("--api-key", default=None)

    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--num-candidates", type=int, default=3)

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Use 0 to process all rows. Resume mode will skip completed candidates.",
    )

    parser.add_argument(
        "--selection",
        choices=["first", "random"],
        default="first",
    )

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help=(
            "Zero-based row index to start from. Usually keep 0 with --resume, "
            "because completed rows are skipped automatically."
        ),
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing dataset output CSV and skip completed Task_ID/Candidate_ID pairs.",
    )

    args = parser.parse_args()

    api_key = (
        args.api_key
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("API_KEY")
    )

    if not api_key:
        raise ValueError(
            "API key not found. Set DEEPSEEK_API_KEY, OPENAI_API_KEY, or pass --api-key."
        )

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    client = OpenAI(
        api_key=api_key,
        base_url=args.base_url,
    )

    dataset_paths = {
        "embpp": args.embpp_path,
        "humaneval": args.humaneval_path,
        "leetcode": args.leetcode_path,
    }

    if args.dataset == "all":
        selected_datasets = ["embpp", "humaneval", "leetcode"]
    else:
        selected_datasets = [args.dataset]

    all_results = []

    for dataset_key in selected_datasets:
        result_df = process_dataset(
            dataset_key=dataset_key,
            dataset_path=dataset_paths[dataset_key],
            output_dir=args.output_dir,
            client=client,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            num_candidates=args.num_candidates,
            limit=args.limit,
            selection=args.selection,
            seed=args.seed,
            start_index=args.start_index,
            resume=args.resume,
        )

        all_results.append(result_df)

    save_combined_outputs(args.output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()