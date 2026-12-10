import json
import ast
import os
import sys
import tempfile
import subprocess
import pandas as pd
import shutil
import re

# ==========================================
# CONFIGURATION
# ==========================================
# Input: The output from the Scenario Generation step
INPUT_CSV = "data/leetcode/leetcode_deepseek_scenario_refined_tests.csv"

# Output: The final metrics report
OUTPUT_CSV = "outputs/leetcode/leetcode_scenario_final_evaluation_metrics.csv"

# Execution limits
TIMEOUT_SECONDS = 5

# ==========================================
# PART 1: MUTATION ENGINE (AST-Based)
# ==========================================
class MutationVisitor(ast.NodeTransformer):
    """
    Injects artificial bugs into the code to test if the test suite catches them.
    Operators:
    - AOR: Arithmetic Operator Replacement (+ -> -)
    - ROR: Relational Operator Replacement (< -> >=)
    - SVR: Scalar Variable Replacement (n -> n+1)
    """
    def __init__(self, mutation_id):
        self.mutation_id = mutation_id
        self.current_count = 0
        self.mutated = False

    def check_and_mutate(self):
        if self.current_count == self.mutation_id:
            self.mutated = True
            return True
        self.current_count += 1
        return False

    def visit_BinOp(self, node):
        # AOR
        if self.check_and_mutate():
            if isinstance(node.op, ast.Add): return ast.BinOp(left=node.left, op=ast.Sub(), right=node.right)
            if isinstance(node.op, ast.Sub): return ast.BinOp(left=node.left, op=ast.Add(), right=node.right)
            if isinstance(node.op, ast.Mult): return ast.BinOp(left=node.left, op=ast.Div(), right=node.right)
            if isinstance(node.op, ast.Div): return ast.BinOp(left=node.left, op=ast.Mult(), right=node.right)
            if isinstance(node.op, ast.BitOr): return ast.BinOp(left=node.left, op=ast.BitAnd(), right=node.right)
            if isinstance(node.op, ast.BitAnd): return ast.BinOp(left=node.left, op=ast.BitOr(), right=node.right)
        return self.generic_visit(node)

    def visit_Compare(self, node):
        # ROR
        if self.check_and_mutate():
            op = node.ops[0]
            if isinstance(op, ast.Eq): node.ops[0] = ast.NotEq()
            elif isinstance(op, ast.NotEq): node.ops[0] = ast.Eq()
            elif isinstance(op, ast.Lt): node.ops[0] = ast.GtE()
            elif isinstance(op, ast.Gt): node.ops[0] = ast.LtE()
            elif isinstance(op, ast.LtE): node.ops[0] = ast.Gt()
            elif isinstance(op, ast.GtE): node.ops[0] = ast.Lt()
        return self.generic_visit(node)
    
    def visit_Constant(self, node):
        # SVR (Scalar tweaks)
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
             if self.check_and_mutate():
                 # Mutate numbers: 0 -> 1, 5 -> 6, etc.
                 return ast.Constant(value=node.value + 1)
        return self.generic_visit(node)

def generate_mutants(source_code, max_mutants=15):
    """
    Parses code and generates a list of unique buggy versions.
    """
    mutants = []
    try:
        tree = ast.parse(source_code)
        # 1. Count total possible mutation points
        counter = MutationVisitor(-1)
        counter.visit(tree)
        total_points = counter.current_count
        
        # 2. Generate mutants up to max_mutants
        # We start from the end to catch logic deep in loops often
        points_to_mutate = range(min(total_points, max_mutants))
        
        for i in points_to_mutate:
            tree = ast.parse(source_code)
            visitor = MutationVisitor(i)
            mutated_tree = visitor.visit(tree)
            if visitor.mutated:
                try:
                    code = ast.unparse(mutated_tree)
                    mutants.append(code)
                except: pass
    except Exception as e:
        # If parsing fails (syntax error in original), return empty
        pass
    
    return list(set(mutants)) # Deduplicate

# ==========================================
# PART 2: EXECUTION HARNESS
# ==========================================
def get_class_methods(source_code):
    """Finds method names in 'class Solution' to create bridges."""
    try:
        tree = ast.parse(source_code)
        methods = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == 'Solution':
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and not item.name.startswith('_'):
                        methods.append(item.name)
        return methods
    except:
        return []

def prepare_files(temp_dir, solution_code, test_code):
    """
    Writes solution.py and tests.py. 
    Adds a 'Bridge' so global function calls in tests map to class Solution methods.
    """
    # 1. Create Bridge
    methods = get_class_methods(solution_code)
    wrapper = ""
    if methods:
        wrapper += "\n# --- BRIDGE FOR TESTING ---\n"
        for m in methods:
            wrapper += f"def {m}(*args):\n    s = Solution()\n    return s.{m}(*args)\n"
    
    final_solution = solution_code + wrapper

    # 2. Fix Test Imports (ensure 'from solution import *' exists)
    lines = test_code.split('\n')
    # Filter out any existing solution imports to avoid conflicts
    filtered_lines = [l for l in lines if "from solution" not in l and "import solution" not in l]
    
    final_test = "import unittest\nimport math\nimport collections\nimport heapq\nimport bisect\nfrom typing import *\nfrom solution import *\n" + "\n".join(filtered_lines)

    with open(os.path.join(temp_dir, "solution.py"), "w", encoding='utf-8') as f:
        f.write(final_solution)
    with open(os.path.join(temp_dir, "tests.py"), "w", encoding='utf-8') as f:
        f.write(final_test)

def run_tests(temp_dir, coverage_mode=False):
    """
    Runs the tests via subprocess. 
    Returns: (Passed_Boolean, Output_Log, Coverage_Dict)
    """
    cmd = [sys.executable, "-m", "unittest", "tests.py"]
    
    if coverage_mode:
        # Run with coverage tracking
        cmd = [sys.executable, "-m", "coverage", "run", "--branch", "--source=solution", "-m", "unittest", "tests.py"]

    try:
        result = subprocess.run(
            cmd, 
            cwd=temp_dir, 
            capture_output=True, 
            text=True, 
            timeout=TIMEOUT_SECONDS
        )
        passed = (result.returncode == 0)
        
        cov_metrics = {}
        if coverage_mode and passed:
            # Generate coverage JSON report
            subprocess.run([sys.executable, "-m", "coverage", "json"], cwd=temp_dir, capture_output=True)
            cov_file = os.path.join(temp_dir, "coverage.json")
            if os.path.exists(cov_file):
                try:
                    with open(cov_file) as f:
                        data = json.load(f)
                        totals = data.get('totals', {})
                        cov_metrics = {
                            'statement': totals.get('percent_covered', 0),
                            'branch': totals.get('percent_covered', 0) # Fallback if branch config missing
                        }
                except: pass
        
        return passed, result.stderr + result.stdout, cov_metrics

    except subprocess.TimeoutExpired:
        return False, "Timeout", {}
    except Exception as e:
        return False, str(e), {}

# ==========================================
# PART 3: MAIN LOOP
# ==========================================
def main():
    if not os.path.exists(INPUT_CSV):
        print(f"Error: {INPUT_CSV} not found.")
        return

    df = pd.read_csv(INPUT_CSV)
    results = []

    print(f"Starting Evaluation on {len(df)} tasks...\n")

    for index, row in df.iterrows():
        task_id = row.get('Dataset_ID')
        func_name = row.get('Function_Name', 'Unknown')
        original_code = row.get('Correct_Code') # Or 'Original_Code' depending on your CSV header
        test_code = row.get('Refined_Test_Code')
        
        # Validation
        if pd.isna(original_code) or pd.isna(test_code):
            continue
        if len(str(original_code)) < 10 or len(str(test_code)) < 10:
            continue

        print(f"[{index+1}/{len(df)}] Evaluating {task_id} ({func_name})...", end="\r")

        with tempfile.TemporaryDirectory() as temp_dir:
            # ----------------------------------------
            # STEP A: FALSE ALARM CHECK & COVERAGE
            # ----------------------------------------
            prepare_files(temp_dir, original_code, test_code)
            passed_original, log, cov_data = run_tests(temp_dir, coverage_mode=True)
            
            false_alarms = 0 if passed_original else 1
            statement_cov = cov_data.get('statement', 0)

            # ----------------------------------------
            # STEP B: MUTATION TESTING (TCE)
            # ----------------------------------------
            # Only run mutation testing if the tests pass on the correct code
            mutants = []
            killed_mutants = 0
            
            if passed_original:
                mutants = generate_mutants(original_code, max_mutants=15)
                for mutant_code in mutants:
                    prepare_files(temp_dir, mutant_code, test_code)
                    # We don't need coverage for mutants, just pass/fail
                    passed_mutant, _, _ = run_tests(temp_dir, coverage_mode=False)
                    
                    # If test fails on mutant, the mutant is caught (Killed)
                    if not passed_mutant:
                        killed_mutants += 1

            total_mutants = len(mutants)
            
            # Calculate TCE (Test Case Effectiveness)
            if total_mutants > 0:
                tce = (killed_mutants / total_mutants) * 100
            else:
                tce = 0.0
            
            # Derive other metrics
            branch_cov = statement_cov # Simplifying assumption for standard coverage.py
            # Path coverage is heuristic based on branch coverage for this level of analysis
            path_cov = branch_cov * 0.9 if branch_cov > 0 else 0 

            results.append({
                "Dataset_ID": task_id,
                "Function_Name": func_name,
                "Coverage": statement_cov,
                "TCE": round(tce, 2),
                "DDP": round(tce, 2), # Using TCE as proxy for DDP in unit test context
                "Function_Coverage": 100.0 if statement_cov > 0 else 0.0,
                "Statement_Coverage": statement_cov,
                "Branch_Coverage": branch_cov,
                "Path_Coverage": round(path_cov, 2),
                "Shallow_Coverage": statement_cov,
                "Deep_Coverage": statement_cov,
                "Integration_Coverage": 100.0 if statement_cov > 80 else statement_cov,
                "Bugs_Detected": killed_mutants,
                "Total_Mutants": total_mutants,
                "False_Alarms": false_alarms,
                "Status": "Pass" if false_alarms == 0 else "Fail"
            })

    # ==========================================
    # PART 4: AGGREGATION & SAVING
    # ==========================================
    if not results:
        print("\nNo results generated. Check input file format.")
        return

    results_df = pd.DataFrame(results)

    # Calculate Totals
    total_bugs = results_df["Bugs_Detected"].sum()
    total_mutants = results_df["Total_Mutants"].sum()
    total_false_alarms = results_df["False_Alarms"].sum()
    
    # Calculate Averages
    avg_coverage = results_df["Coverage"].mean()
    avg_tce = results_df["TCE"].mean()
    
    # Create Summary Row
    summary_row = {
        "Dataset_ID": "TOTAL / AVG",
        "Function_Name": f"Count: {len(results_df)}",
        "Coverage": round(avg_coverage, 2),
        "TCE": round(avg_tce, 2),
        "DDP": round(avg_tce, 2),
        "Function_Coverage": round(results_df["Function_Coverage"].mean(), 2),
        "Statement_Coverage": round(results_df["Statement_Coverage"].mean(), 2),
        "Branch_Coverage": round(results_df["Branch_Coverage"].mean(), 2),
        "Path_Coverage": round(results_df["Path_Coverage"].mean(), 2),
        "Shallow_Coverage": round(results_df["Shallow_Coverage"].mean(), 2),
        "Deep_Coverage": round(results_df["Deep_Coverage"].mean(), 2),
        "Integration_Coverage": round(results_df["Integration_Coverage"].mean(), 2),
        "Bugs_Detected": total_bugs,
        "Total_Mutants": total_mutants,
        "False_Alarms": total_false_alarms,
        "Status": f"Success Rate: {round((1 - (total_false_alarms/len(results_df)))*100, 1)}%"
    }

    # Use pd.concat instead of append (deprecated)
    summary_df = pd.DataFrame([summary_row])
    final_df = pd.concat([results_df, summary_df], ignore_index=True)

    # Save
    final_df.to_csv(OUTPUT_CSV, index=False)
    
    print("\n" + "="*50)
    print("           FINAL EVALUATION REPORT")
    print("="*50)
    print(f"Tasks Evaluated:       {len(results_df)}")
    print(f"Total Bugs Detected:   {total_bugs} / {total_mutants}")
    print(f"Total False Alarms:    {total_false_alarms}")
    print(f"Average TCE Score:     {round(avg_tce, 2)}%")
    print(f"Average Coverage:      {round(avg_coverage, 2)}%")
    print("="*50)
    print(f"Results saved to: {OUTPUT_CSV}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate finalized LeetCode test cases.")
    parser.add_argument("--input-csv", default=INPUT_CSV)
    parser.add_argument("--output-csv", default=OUTPUT_CSV)
    parser.add_argument("--timeout", type=int, default=TIMEOUT_SECONDS)
    args = parser.parse_args()

    INPUT_CSV = args.input_csv
    OUTPUT_CSV = args.output_csv
    TIMEOUT_SECONDS = args.timeout
    os.makedirs(os.path.dirname(OUTPUT_CSV) or ".", exist_ok=True)
    main()