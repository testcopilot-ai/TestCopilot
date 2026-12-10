#!/usr/bin/env python3
"""
Zero-Shot unit-test generation for HumanEval, MBPP, and LeetCode.

The LLM prompt contains only:
  1) the natural-language functional requirement; and
  2) the canonical method/function signature.

No scenario, ranked example, reference implementation, mutant, hidden test,
coverage result, or execution feedback is sent to the model.

This is a clean reconstruction of the missing generator, not a recovered copy
of the deleted original script.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


ALIASES = {
    "id": ["Dataset_ID", "dataset_id", "task_id", "Task_ID", "problem_id", "id"],
    "requirement": [
        "Functional_Requirement", "functional_requirement", "requirement",
        "description", "task_description", "text", "prompt", "docstring"
    ],
    "signature": [
        "Method_Signature", "method_signature", "signature",
        "function_signature", "canonical_signature", "Signature"
    ],
    "signature_source": [
        "Code", "code", "Correct_Code", "correct_code", "solution",
        "canonical_solution", "reference_code"
    ],
    "entry_point": ["entry_point", "Function_Name", "function_name", "method_name"],
}


def clean_value(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_column(columns: Sequence[str], requested: Optional[str], aliases: Sequence[str]) -> Optional[str]:
    if requested and requested.lower() != "auto":
        if requested in columns:
            return requested
        normalized = {normalize_name(c): c for c in columns}
        return normalized.get(normalize_name(requested))

    normalized = {normalize_name(c): c for c in columns}
    for alias in aliases:
        found = normalized.get(normalize_name(alias))
        if found:
            return found
    return None


def read_input(path: str, sheet_name: Optional[str] = None) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path, dtype=object, keep_default_na=False)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_path, sheet_name=sheet_name or 0, dtype=object).fillna("")
    if suffix in {".jsonl", ".ndjson"}:
        rows: List[Dict[str, Any]] = []
        with file_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
        return pd.DataFrame(rows)
    if suffix == ".json":
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("data", data.get("tasks", [data]))
        if not isinstance(data, list):
            raise ValueError("JSON input must contain a list of task objects.")
        return pd.DataFrame(data)
    raise ValueError("Supported input formats: .csv, .xlsx, .xls, .json, .jsonl")


def signature_from_ast_node(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args_text = ast.unparse(node.args)
    signature = f"def {node.name}({args_text})"
    if node.returns is not None:
        signature += f" -> {ast.unparse(node.returns)}"
    return signature + ":"


def parse_prompt_function(prompt: str) -> Tuple[str, str]:
    """Extract a HumanEval-style function signature and docstring from prompt text."""
    try:
        tree = ast.parse(prompt)
    except SyntaxError:
        tree = None

    if tree:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return signature_from_ast_node(node), (ast.get_docstring(node) or "").strip()

    match = re.search(
        r"(?ms)^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\((.*?)\)\s*(?:->\s*([^:\n]+))?\s*:",
        prompt
    )
    if not match:
        return "", ""
    args = match.group(2).strip()
    signature = f"def {match.group(1)}({args})"
    if match.group(3):
        signature += f" -> {match.group(3).strip()}"
    return signature + ":", ""


def extract_signature_from_source(source: str, target_name: str = "") -> str:
    """Extract only a function/method header; the implementation body is never sent to the LLM."""
    if not source:
        return ""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""

    functions: List[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "Solution":
            functions.extend(
                child for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                and not child.name.startswith("_")
            )

    if target_name:
        for node in functions:
            if node.name == target_name:
                return signature_from_ast_node(node)
    if functions:
        return signature_from_ast_node(functions[0])
    return ""


def extract_requirement(raw: str) -> str:
    """If the source is a HumanEval-style prompt, retain its docstring only."""
    raw = (raw or "").strip()
    if not raw:
        return ""
    signature, docstring = parse_prompt_function(raw)
    if signature and docstring:
        return docstring
    # Also support a field containing "Functional Requirement: ...".
    raw = re.sub(r"^\s*(?:functional\s+requirement|requirement)\s*:\s*", "", raw, flags=re.I)
    return raw.strip()


def get_task_inputs(
    row: pd.Series,
    requirement_col: Optional[str],
    signature_col: Optional[str],
    signature_source_col: Optional[str],
    id_col: Optional[str],
) -> Tuple[str, str, str]:
    columns = list(row.index)

    id_name = find_column(columns, id_col, ALIASES["id"])
    req_name = find_column(columns, requirement_col, ALIASES["requirement"])
    sig_name = find_column(columns, signature_col, ALIASES["signature"])
    source_name = find_column(columns, signature_source_col, ALIASES["signature_source"])
    entry_name = find_column(columns, None, ALIASES["entry_point"])

    task_id = clean_value(row[id_name]) if id_name else ""
    raw_requirement = clean_value(row[req_name]) if req_name else ""
    requirement = extract_requirement(raw_requirement)

    signature = clean_value(row[sig_name]) if sig_name else ""
    if not signature:
        # HumanEval-style records keep the signature and docstring in "prompt".
        prompt_name = find_column(columns, None, ["prompt"])
        if prompt_name:
            prompt_signature, prompt_doc = parse_prompt_function(clean_value(row[prompt_name]))
            signature = prompt_signature
            if not requirement and prompt_doc:
                requirement = prompt_doc

    if not signature and source_name:
        target_name = clean_value(row[entry_name]) if entry_name else ""
        signature = extract_signature_from_source(clean_value(row[source_name]), target_name)

    # Some LeetCode tables use a separate function-name field plus a signature-less
    # parameter description. Do not invent missing parameters: require a real signature.
    return task_id, requirement, signature


def build_messages(requirement: str, signature: str, tests_per_task: int) -> List[Dict[str, str]]:
    try:
        parsed = ast.parse(signature + "\n    pass")
        fn = next(
            node for node in parsed.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
        positional = list(fn.args.posonlyargs) + list(fn.args.args)
        is_method = bool(positional and positional[0].arg == "self")
        if is_method:
            import_instruction = "Start with `from solution import Solution`, create `sol = Solution()`, and call `sol." + fn.name + "(...)`."
        else:
            import_instruction = (
                f"Start with `from solution import {fn.name}` and call `{fn.name}(...)`."
            )
    except Exception:
        import_instruction = (
            "Use the target from the `solution` module; do not invent an implementation."
        )

    system = (
        "You are an expert Python unit-test designer. Generate tests, not implementation code. "
        "Use only the functional requirement and function/method signature in the user message. "
        "Do not assume access to a reference implementation, source-code body, hidden tests, "
        "mutants, execution results, coverage, scenarios, or examples. "
        "Return only executable pytest code, without Markdown fences or explanatory prose."
    )
    user = f"""Generate exactly {tests_per_task} distinct initial Python unit test cases.

Functional requirement:
{requirement}

Method/function signature:
{signature}

Requirements:
- Use only the requirement and signature above to derive inputs and expected outcomes.
- Write exactly {tests_per_task} independent pytest test functions named test_case_01, test_case_02, etc.
- Each test must contain at least one meaningful assert statement.
- Cover ordinary inputs, boundary conditions, and relevant edge cases implied by the requirement.
- Do not use scenarios, few-shot examples, external files, network access, randomness, or hidden information.
- Do not write or modify the implementation.
- {import_instruction}
- The evaluator provides the target implementation in a module named `solution`; include the required import.
- Include only additional imports that are genuinely needed; prefer Python standard-library imports.
- Return Python code only.
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


class ChatCompletionsClient:
    def __init__(self, provider: str, api_key: str, base_url: str, model: str,
                 timeout: int = 120, max_tokens: int = 5000):
        if not api_key:
            raise ValueError(
                "API key is missing. Set DEEPSEEK_API_KEY or OPENAI_API_KEY in your environment/.env file."
            )
        self.provider = provider
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.session = requests.Session()

    def generate(self, messages: List[Dict[str, str]], temperature: float, retries: int) -> str:
        url = self.base_url
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_error: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                response = self.session.post(
                    url, headers=headers, json=payload, timeout=self.timeout
                )
                if response.status_code != 200:
                    raise RuntimeError(
                        f"API HTTP {response.status_code}: {response.text[:1000]}"
                    )
                data = response.json()
                return data["choices"][0]["message"]["content"].strip()
            except Exception as exc:
                last_error = exc
                if attempt < retries:
                    time.sleep(min(2 ** attempt, 20))
        raise RuntimeError(f"LLM request failed after {retries} attempts: {last_error}")


def clean_model_code(text: str) -> str:
    text = (text or "").strip()
    fenced = re.findall(r"```(?:python|py)?\s*(.*?)```", text, flags=re.I | re.S)
    if fenced:
        text = "\n\n".join(part.strip() for part in fenced if part.strip())
    text = re.sub(r"^\s*Here(?:'s| is).*?\n", "", text, flags=re.I)
    return text.strip()


def count_test_functions(code: str) -> int:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return len(re.findall(r"(?m)^\s*def\s+test_[A-Za-z0-9_]*\s*\(", code))
    return sum(
        1 for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    )


def make_client(args: argparse.Namespace) -> ChatCompletionsClient:
    provider = args.provider.lower()
    if provider == "deepseek":
        api_key = os.getenv("DEEPSEEK_API_KEY", "")
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        model = args.model or os.getenv("DEEPSEEK_MODEL", "deepseek-coder")
    else:
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        model = args.model or os.getenv("OPENAI_MODEL", "gpt-4-turbo")
    return ChatCompletionsClient(
        provider, api_key, base_url, model, args.timeout, args.max_tokens
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Zero-Shot pytest tests from functional requirements and signatures only."
    )
    parser.add_argument("--dataset", required=True, choices=["humaneval", "mbpp", "leetcode"])
    parser.add_argument("--input", required=True, help="CSV, XLSX, JSON, or JSONL input file.")
    parser.add_argument("--output", default=None, help="Output CSV path.")
    parser.add_argument("--id-col", default="auto")
    parser.add_argument("--requirement-col", default="auto")
    parser.add_argument("--signature-col", default="auto")
    parser.add_argument("--signature-source-col", default="auto",
                        help="Optional source column used only to extract a signature if no signature column exists.")
    parser.add_argument("--sheet-name", default=None)
    parser.add_argument("--provider", choices=["deepseek", "openai"], default=os.getenv("LLM_PROVIDER", "deepseek"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--tests-per-task", type=int, default=14)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=5000)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="Check input mapping and print task IDs/signatures without calling the LLM.")
    args = parser.parse_args()

    if args.tests_per_task < 1:
        raise ValueError("--tests-per-task must be at least 1.")

    df = read_input(args.input, args.sheet_name)
    if df.empty:
        raise ValueError("The input file contains no task rows.")

    output_path = Path(args.output or f"outputs/zeroshot/{args.dataset}_zeroshot_tests.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    completed_ids = set()
    existing_rows: List[Dict[str, Any]] = []
    if args.resume and output_path.exists():
        old = pd.read_csv(output_path, dtype=object, keep_default_na=False)
        existing_rows = old.to_dict("records")
        completed_ids = {
            clean_value(row.get("Dataset_ID"))
            for row in existing_rows
            if clean_value(row.get("Status")) == "generated"
        }

    end = len(df) if args.limit is None else min(len(df), args.start + args.limit)
    if args.start < 0 or args.start >= len(df):
        raise ValueError("--start is outside the input dataset.")
    rows = existing_rows
    client = None if args.dry_run else make_client(args)

    for index in range(args.start, end):
        source_row = df.iloc[index]
        task_id, requirement, signature = get_task_inputs(
            source_row, args.requirement_col, args.signature_col,
            args.signature_source_col, args.id_col
        )
        if not task_id:
            task_id = str(index)

        if args.resume and task_id in completed_ids:
            continue

        if args.dry_run:
            print(f"[{index + 1}/{end}] {args.dataset} / {task_id}")
            print(f"  Requirement: {requirement[:180]}")
            print(f"  Signature:   {signature}")
            continue

        result: Dict[str, Any] = {
            "Dataset": args.dataset,
            "Dataset_ID": task_id,
            "Functional_Requirement": requirement,
            "Method_Signature": signature,
            "Testcases": "",
            "Generated_Test_Count": 0,
            "Status": "error",
            "Error": "",
        }

        try:
            if not requirement:
                raise ValueError("Functional requirement could not be resolved.")
            if not signature or not re.search(r"\bdef\s+[A-Za-z_]\w*\s*\(", signature):
                raise ValueError("A valid function/method signature could not be resolved.")

            messages = build_messages(requirement, signature, args.tests_per_task)
            # Only `requirement` and `signature` are placed in the user prompt.
            raw = client.generate(messages, args.temperature, args.retries)
            code = clean_model_code(raw)
            ast.parse(code)

            result["Testcases"] = code
            result["Generated_Test_Count"] = count_test_functions(code)
            result["Status"] = "generated"
            if result["Generated_Test_Count"] != args.tests_per_task:
                result["Error"] = (
                    f"Requested {args.tests_per_task} test functions; "
                    f"model returned {result['Generated_Test_Count']}."
                )
        except Exception as exc:
            result["Error"] = str(exc)

        rows.append(result)
        print(
            f"[{index + 1}/{end}] {task_id}: {result['Status']} "
            f"({result['Generated_Test_Count']} test functions)"
        )

        if (len(rows) % max(1, args.checkpoint_every)) == 0:
            pd.DataFrame(rows).to_csv(output_path, index=False)

    if not args.dry_run:
        pd.DataFrame(rows).to_csv(output_path, index=False)
        print(f"\nSaved: {output_path}")
        print(f"Rows in output: {len(rows)}")


if __name__ == "__main__":
    main()
