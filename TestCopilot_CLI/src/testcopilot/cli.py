"""Installed command line for the TestCopilot function-level and research workflows."""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

from . import __version__
from .protocol import io, refinement, generation, evaluation, pools
from .context import SCGF

DEFAULTS = {
    "backend":"openai", "model":"gpt-4-turbo", "temperature":0.2, "max_tokens":None,
    "timeout":120, "sleep":0.2, "local_port":8000,
    "initial_count":3, "scenario_count":6, "context_candidates":8, "context_top_k":3,
    "context_iterations":3, "theta_ctx":0.85, "alpha":0.4,
    "embedding_model":"sentence-transformers/all-MiniLM-L6-v2",
    "nli_model":"MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    "nli_device":-1, "context_mode":"scgf", "max_retries":3,
    "generation_call_limit":None, "refinement_call_limit":None
}
# Role-specific overrides allow exact model IDs/decoding budgets without fallback.
MODEL_KEYS = {"backend","model","temperature","max_tokens","timeout","sleep","local_port"}
STAGES = ("initial","rank","context","scenarios","instantiate","validate")
UPSTREAM = {
    "gpt-validation":"mainchatgpt", "deepseek-validation":"maindeepseek",
    "legacy-scenarios":"mainscenarios", "legacy-scenario-metrics":"mainscenariometrics",
    "legacy-paired-metrics":"mainagentmetrics", "mutation-audit-v3":"mutation_audit_v3",
    "real-generate":"generate_swebench_scenarios_agents",
    "real-validate-buggy":"fix_validate_swebench_django_tests",
    "real-validate-fixed":"validate_swebench_fixed_version"
}

def config(path=None):
    supplied = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    if not isinstance(supplied,dict):
        raise ValueError("Config must be a JSON object")
    unknown = set(supplied)-set(DEFAULTS)-{"generation","validation","repair"}
    if unknown:
        raise ValueError("Unknown config keys: "+", ".join(sorted(unknown)))
    c = dict(DEFAULTS, **{k:v for k,v in supplied.items() if k in DEFAULTS})
    for role in ("generation","validation","repair"):
        override = supplied.get(role,{})
        if not isinstance(override,dict) or set(override)-MODEL_KEYS:
            raise ValueError("Invalid model settings for "+role)
        c[role] = {k:c[k] for k in MODEL_KEYS} | override
        validate_model(c[role])
    for k in ("initial_count","scenario_count","context_candidates","context_top_k","context_iterations"):
        if type(c[k])!=int or c[k]<1: raise ValueError(k+" must be a positive integer")
    if c["context_top_k"]>c["context_candidates"]: raise ValueError("context_top_k exceeds context_candidates")
    if type(c["max_retries"])!=int or not 0<=c["max_retries"]<=3:
        raise ValueError("max_retries must be 0..3")
    for k in ("alpha","theta_ctx"):
        if not isinstance(c[k],(int,float)) or not 0<=c[k]<=1: raise ValueError(k+" must be within [0,1]")
    for k in ("generation_call_limit","refinement_call_limit"):
        if c[k] is not None and (type(c[k])!=int or c[k]<1): raise ValueError(k+" must be a positive integer or null")
    if c["context_mode"] not in ("scgf","pilot"):
        raise ValueError("context_mode must be scgf or pilot")
    return c

def validate_model(v):
    if v["backend"] not in ("openai","api","local") or not isinstance(v["model"],str) or not v["model"].strip():
        raise ValueError("Explicit model and backend (openai/api/local) required")
    if v["backend"]=="local" and v["model"] != refinement.CODER_MODEL:
        raise ValueError("Local backend requires the exact DeepSeek-Coder-6.7B-Instruct checkpoint")
    if not isinstance(v["temperature"],(int,float)) or not 0<=v["temperature"]<=2: raise ValueError("Bad temperature")
    if v["max_tokens"] is not None and (type(v["max_tokens"])!=int or v["max_tokens"]<1): raise ValueError("Bad max_tokens")
    if not isinstance(v["timeout"],(int,float)) or v["timeout"]<=0 or not isinstance(v["sleep"],(int,float)) or v["sleep"]<0: raise ValueError("Bad model timeout/sleep")
    if type(v["local_port"])!=int or not 1<=v["local_port"]<=65535: raise ValueError("Bad local port")

def args_for(c,role):
    return SimpleNamespace(**(c | c[role] | {"limit":None}))

def fresh(path):
    p=Path(path)
    p.mkdir(parents=True,exist_ok=True)
    if any(p.iterdir()):
        raise ValueError("Output directory must be empty: "+str(p))
    return p

def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def provenance(out, a, c=None, inputs=()):
    io.obj(out/"cli_run.json",{"version":__version__,"command":a.command,"python":sys.version,
        "arguments":{k:v for k,v in vars(a).items() if k not in ("func",)},
        "config":c,"inputs_sha256":{str(p):digest_file(p) for p in inputs if p},
        "protocol":"new_cli_run_not_historical_reconstruction"})

def tasks(a):
    return io.task_rows(a.input,getattr(a,"limit",None))

def save(out,name,rows):
    io.write(out/(name+".jsonl"),rows)
    io.write(out/(name+".csv"),rows)

def require_execution(a):
    if not getattr(a,"accept_execution_risk",False):
        raise ValueError("Offline execution runs arbitrary Python. Use a disposable, network-disabled environment and explicitly pass --accept-execution-risk.")

def allow_model(a):
    if not getattr(a,"allow_model_calls",False):
        raise ValueError("Live model calls require --allow-model-calls (can incur charges). Use --dry-run to inspect inputs without calling a model.")

class Budget:
    def __init__(self,limit):
        self.limit=limit;self.count=0

class Sender:
    """Audited transport: model keys never enter artifact files."""
    def __init__(self,opts,log,budget,role):
        self.opts=opts; self.client=refinement.http_client(opts);self.log=Path(log)
        self.budget=budget; self.role=role; self.last_usage=None
    def __call__(self,body):
        if self.budget.limit is not None and self.budget.count>=self.budget.limit:
            raise refinement.ModelError("Configured model-call limit reached")
        self.budget.count+=1
        event={"role":self.role,"request_sha256":io.sha(body),"model":self.opts.model,"backend":self.opts.backend,"request":json.loads(body),"task_id":getattr(self,"task_id",None)}
        try:
            answer=self.client(body)
            self.last_usage=getattr(self.client,"last_usage",None)
            event.update(reported_model=answer[1],response_sha256=io.sha(answer[0]),response=answer[0],usage=self.last_usage)
            return answer
        except (refinement.ModelError,ValueError) as e:
            event["error"]=str(e)
            raise
        finally:
            with self.log.open("a",encoding="utf-8") as f:f.write(json.dumps(event,ensure_ascii=False)+"\n")

def make_generator(c,out):
    opts=args_for(c,"generation")
    return SCGF(opts,Sender(opts,out/"model_calls.jsonl",Budget(c["generation_call_limit"]),"generation"),out/"generation_trace.jsonl")

def guarded_task(task, test):
    name,sig=refinement.signature(task["Method_Signature"])
    if generation.has_blocked(test) or any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name for n in ast.walk(ast.parse(test))):
        raise ValueError("Representative test contains a possible target implementation or prohibited content")
    ok,reason=refinement.static_check(test,name,sig)
    if not ok: raise ValueError("Representative test invalid: "+reason)
    return test

def do_initial(ts,g,out):
    rows=[];errors=[]
    for task in ts:
        k=io.uid(task)
        try: rows.extend(g.initial(task))
        except refinement.ModelError as e: errors.append({"Dataset_ID":k,"stage":"initial","error":str(e)})
    save(out,"initial_candidates",rows);save(out,"initial_errors",errors)
    return rows

def select_representatives(ts,candidates,a,out):
    mode=a.ranking
    refs=mutants=None
    if mode=="oracle":
        require_execution(a)
        if not all((a.references,a.ranking_mutants,a.evaluation_mutants)):
            raise ValueError("Oracle ranking requires --references, --ranking-mutants and --evaluation-mutants (disjoint)")
        refs=io.reference_map(a.references);mutants=io.mutant_map(a.ranking_mutants,refs)
        final=io.mutant_map(a.evaluation_mutants,refs)
        if any(io.uid(t) not in refs for t in ts):raise ValueError("Missing reference IDs for ranking")
        save(out,"pool_separation",pools.check_disjoint(refs,mutants,final))
    chosen,audit=generation.selection(ts,candidates,mode,refs,mutants,a.exec_timeout,a.jobs)
    save(out,"representatives",chosen);save(out,"ranking_audit",audit)
    return chosen

def load_reps(ts,path):
    lookup=io.index(io.read(path))
    chosen=[]
    for t in ts:
        k=io.uid(t)
        if k not in lookup: continue
        v=io.val(lookup[k],"Representative_Test","Ranked_Test_Case","Testcases")
        chosen.append({"Dataset_ID":k,"Representative_Test":guarded_task(t,v)})
    return chosen

def do_context(ts,g,out):
    rows=[];errors=[]
    for t in ts:
        k=io.uid(t)
        try:
            context,history=g.synthesize(t)
            rows.append({"Dataset_ID":k,"Context":context,"Context_History":history})
        except refinement.ModelError as e: errors.append({"Dataset_ID":k,"stage":"context","error":str(e)})
    save(out,"context",rows);save(out,"context_errors",errors)
    return rows

def list_value(row,key):
    v=row.get(key,[])
    if isinstance(v,str):v=json.loads(v)
    if not isinstance(v,list) or any(not isinstance(x,str) for x in v):
        raise ValueError("Expected list of strings: "+key)
    return v

def do_scenarios(ts,g,reps,contexts,out):
    rr=io.index(reps);cc=io.index(contexts)
    rows=[];errors=[]
    for t in ts:
        k=io.uid(t)
        if k not in rr or k not in cc:
            errors.append({"Dataset_ID":k,"stage":"scenarios","error":"Missing representative or context"});continue
        try:
            sc=g.scenarios(t,guarded_task(t,rr[k]["Representative_Test"]),list_value(cc[k],"Context"))
            rows.append({"Dataset_ID":k,"Scenarios":sc})
        except (refinement.ModelError,ValueError,SyntaxError) as e:errors.append({"Dataset_ID":k,"stage":"scenarios","error":str(e)})
    save(out,"scenarios",rows);save(out,"scenario_errors",errors)
    return rows

def do_instantiate(ts,g,reps,contexts,scenarios,out):
    rr,cc,ss=io.index(reps),io.index(contexts),io.index(scenarios)
    rows=[];errors=[]
    for t in ts:
        k=io.uid(t)
        if any(k not in table for table in (rr,cc,ss)):
            errors.append({"Dataset_ID":k,"stage":"instantiate","error":"Missing stage artifact"});continue
        try:
            s=list_value(ss[k],"Scenarios")
            candidate=g.instantiate(t,guarded_task(t,rr[k]["Representative_Test"]),list_value(cc[k],"Context"),s)
            rows.append(dict(t,Scenarios=json.dumps(s,ensure_ascii=False),Testcases=candidate))
        except (refinement.ModelError,ValueError,SyntaxError) as e:errors.append({"Dataset_ID":k,"stage":"instantiate","error":str(e)})
    save(out,"scenario_generated_tests",rows);save(out,"generation_errors",errors)
    return rows

def do_validate(ts, candidates,c,out):
    lookup=io.index(candidates)
    val_opts=args_for(c,"validation");rep_opts=args_for(c,"repair")
    b=Budget(c["refinement_call_limit"])
    validator=Sender(val_opts,out/"model_calls.jsonl",b,"validation")
    repair=Sender(rep_opts,out/"model_calls.jsonl",b,"repair")
    # Reuse the original bounded loop; route only the prompt selected by its
    # stage, rebuilding transport settings for the configured role.
    def send(body):
        payload=json.loads(body)
        role="validation" if payload["messages"][0]["content"]==refinement.VALIDATOR else "repair"
        opts=val_opts if role=="validation" else rep_opts
        payload.update(model=opts.model,temperature=opts.temperature)
        for key in ("thinking","max_tokens","response_format"):payload.pop(key,None)
        if opts.backend=="api":payload["thinking"]={"type":"disabled"}
        if opts.backend in ("api","openai") and role=="validation":payload["response_format"]={"type":"json_object"}
        if opts.max_tokens is not None:payload["max_tokens"]=opts.max_tokens
        return (validator if role=="validation" else repair)(refinement.pack(payload))
    rows=[]
    for t in ts:
        k=io.uid(t);r=lookup.get(k,{})
        s=r.get("Scenarios",r.get("Generated_Scenarios",r.get("scenarios","")))
        if isinstance(s,list):s=json.dumps(s,ensure_ascii=False)
        if not isinstance(s,str):s=""
        test=io.val(r,"Testcases","Candidate_Test","Generated_Testcases_Initial","test")
        validator.task_id=repair.task_id=k
        row=refinement.process(refinement.Task(k,t["Functional_Requirement"],t["Method_Signature"],s,test),val_opts,send)
        row["Validation_Model"]=val_opts.model;row["Repair_Model"]=rep_opts.model
        row["Functional_Requirement"]=t["Functional_Requirement"];row["Method_Signature"]=t["Method_Signature"];row["Scenarios"]=s
        # Hash in the original loop is pre-transport; model_calls contains actual transmitted hash.
        rows.append(row)
    save(out,"validation_results",rows);save(out,"retained_tests",[r for r in rows if r["Retained"]])
    if rows:io.obj(out/"validation_summary.json",refinement.summarize(rows,val_opts))
    return rows

def run_eval(a,out,rows,ids=None):
    require_execution(a)
    if not a.references or not a.evaluation_mutants:raise ValueError("Evaluation requires --references and --evaluation-mutants")
    refs=io.reference_map(a.references);mutants=io.mutant_map(a.evaluation_mutants,refs)
    if ids is None:ids=list(io.index(rows))
    summary=evaluation.evaluate(rows,refs,mutants,out,engine="pytest",timeout=a.exec_timeout,jobs=a.jobs,coverage=a.coverage,task_ids=ids)
    ref_rows=io.index(io.read(a.references))
    execution=io.read(out/"mutant_outcomes.csv") if (out/"mutant_outcomes.csv").stat().st_size else []
    per_task=io.read(out/"per_task.csv")
    def dataset(k):
        return io.val(ref_rows[k],"Dataset","dataset") or k.split(":")[0].split("/")[0]
    counts=Counter((dataset(x["Dataset_ID"]),x.get("operator",""),x["outcome"]) for x in execution)
    save(out,"execution_accounting_by_operator",[{"Dataset":d,"operator":o,"outcome":s,"count":n} for (d,o,s),n in sorted(counts.items())])
    by_dataset=[]
    for d in sorted({dataset(k) for k in ids}):
        selected=[x for x in per_task if dataset(x["Dataset_ID"])==d]
        # CSV fields are strings; parse only the known numeric/boolean metrics.
        typed=[]
        for x in selected:
            row=dict(x)
            for key in ("reference_cases","reference_pass","reference_fail","reference_error","reference_skip","attempted_mutants","killed","survived","inconclusive_MS_eligible","not_MS_eligible","timeout_runs","harness_error_runs","T_fail","T_false","paired_failing_events","paired_false_alarm_events"):
                row[key]=int(x.get(key) or 0)
            for key in ("MS","MS_resolved","FAR","statement_coverage","branch_coverage"):
                row[key]=float(x[key]) if x.get(key) not in (None,"") else None
            row["reference_suite_pass"]=x.get("reference_suite_pass")=="True"
            typed.append(row)
        by_dataset.append({"Dataset":d,**evaluation.summarize(typed)})
    save(out,"summary_by_dataset",by_dataset)
    print(json.dumps(summary,indent=2))
    return summary

def mutate(a,out):
    from .upstream.mutation_audit_v3 import candidates
    refs=io.reference_map(a.references);manifest=[]
    entries=io.index(io.read(a.references))
    for k,code in refs.items():
        ds=a.dataset or io.val(entries[k],"Dataset","dataset")
        if ds not in ("HumanEval","MBPP","LeetCode"):
            raise ValueError("Provide --dataset or Dataset in reference records (HumanEval/MBPP/LeetCode)")
        for i,row in enumerate(candidates(code,ds,a.cap or (40 if ds=="LeetCode" else 15)),1):
            row.update(Dataset_ID=k,Dataset=ds,mutant_id=f"{k}:mutant:{i}",reference_sha256=io.sha(code),
                mutant_sha256=io.sha(row["code"]),equivalence_status="NOT_ASSESSED",manually_excluded=0)
            manifest.append(row)
    save(out,"mutant_manifest",manifest)
    save(out,"evaluation_mutants",[r for r in manifest if r["generation_status"]=="RETAINED"])
    counts=Counter((r["Dataset"],r["operator"],r["generation_status"]) for r in manifest)
    save(out,"generation_accounting",[{"Dataset":d,"operator":op,"status":s,"count":n} for (d,op,s),n in sorted(counts.items())])

def import_data(a,out):
    """Explicitly map a user's historical table without inventing IDs or sources."""
    source=io.read(a.input)
    if not source:raise ValueError("Empty input table")
    columns=[a.id_column,a.requirement_column,a.signature_column,a.reference_column,a.scenario_column,a.candidate_column,a.representative_column]
    absent=[x for x in columns if x and x not in source[0]]
    if absent:raise ValueError("Missing columns: "+", ".join(absent)+"; inspect data headers first")
    tasks_raw=[];refs=[];candidates=[];reps=[]
    for row in source:
        raw_id=io.val(row,a.id_column).strip()
        if not raw_id:raise ValueError("Missing task ID; cannot join by row order")
        k=f"{a.dataset}:{raw_id}" if a.namespace_ids else raw_id
        t={"Dataset_ID":k,"Dataset":a.dataset,"Functional_Requirement":io.val(row,a.requirement_column),
           "Method_Signature":io.val(row,a.signature_column) if a.signature_column else ""}
        tasks_raw.append(t)
        if a.reference_column:
            code=io.val(row,a.reference_column)
            if not code:raise ValueError(f"{k}: missing reference source")
            compile(code,"<reference>","exec")
            refs.append({"Dataset_ID":k,"Dataset":a.dataset,"reference":code,"reference_sha256":io.sha(code)})
        if a.candidate_column:
            scenario=row.get(a.scenario_column,"") if a.scenario_column else ""
            if isinstance(scenario,(list,dict)):scenario=json.dumps(scenario,ensure_ascii=False)
            if not isinstance(scenario,str):scenario=""
            candidates.append(dict(Dataset_ID=k,Scenarios=scenario,Testcases=io.val(row,a.candidate_column)))
        if a.representative_column:
            reps.append({"Dataset_ID":k,"Representative_Test":io.val(row,a.representative_column)})
    # Validate all IDs and project requirements/signatures before writing outputs.
    io.index(tasks_raw)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"tasks.jsonl";io.write(p,tasks_raw);ts=io.task_rows(p)
    save(out,"tasks",ts)
    if refs:save(out,"references",refs)
    if candidates:
        if not a.scenario_column:print("WARNING: candidates have no scenarios; validation requires scenario content.",file=sys.stderr)
        save(out,"existing_candidates",candidates)
    if reps:save(out,"representatives",reps)

def export_tests(a,out):
    rows=io.index(io.read(a.input)); entries=[]
    for k,row in rows.items():
        if str(row.get("Retained","")).lower() in ("false","0"):continue
        test=io.test_text(row)
        if not test:continue
        compile(test,"<test>","exec")
        filename="test_"+io.sha(k)[:20]+".py"
        (out/filename).write_text(test+"\n",encoding="utf-8")
        entries.append({"Dataset_ID":k,"filename":filename,"source_sha256":io.sha(test),"file_sha256":digest_file(out/filename)})
    save(out,"export_index",entries)

def add_pipeline_args(p):
    p.add_argument("--input",required=True,help="Task records with stable IDs, requirements and signatures")
    p.add_argument("--out",required=True,help="New/empty output directory")
    p.add_argument("--config",help="JSON config")
    p.add_argument("--limit",type=int)
    p.add_argument("--dry-run",action="store_true",help="Validate/project inputs only; no model or test execution")
    p.add_argument("--allow-model-calls",action="store_true")
def add_eval_args(p):
    p.add_argument("--references",help="ID-mapped reference sources; offline only")
    p.add_argument("--evaluation-mutants",help="Retained evaluation mutant records; offline only")
    p.add_argument("--exec-timeout",type=int,default=30)
    p.add_argument("--jobs",type=int,default=1)
    p.add_argument("--coverage",action="store_true")
    p.add_argument("--accept-execution-risk",action="store_true")
def add_rank_args(p):
    p.add_argument("--ranking",choices=["nonoracle","oracle"],default="nonoracle")
    p.add_argument("--ranking-mutants",help="Distinct ranking pool; offline only")
    add_eval_args(p)

def parse(argv=None):
    root=argparse.ArgumentParser(prog="testcopilot",description=__doc__)
    root.add_argument("--version",action="version",version=__version__)
    sub=root.add_subparsers(dest="command",required=True)
    p=sub.add_parser("doctor",help="Check interpreter, extras and key presence; no API calls");p.add_argument("--config")
    p=sub.add_parser("self-test",help="Offline self-test (synthetic fixtures only)")
    p=sub.add_parser("prepare",help="Export only task ID, requirement and signature");add_pipeline_args(p)
    p=sub.add_parser("import-data",help="Map historical CSV/XLSX/JSONL columns explicitly into separated stage inputs")
    p.add_argument("--input",required=True);p.add_argument("--out",required=True)
    p.add_argument("--dataset",required=True,choices=["HumanEval","MBPP","LeetCode"])
    p.add_argument("--id-column",required=True);p.add_argument("--requirement-column",required=True);p.add_argument("--signature-column")
    p.add_argument("--reference-column");p.add_argument("--candidate-column");p.add_argument("--scenario-column");p.add_argument("--representative-column")
    p.add_argument("--namespace-ids",action="store_true",help="Prefix IDs with Dataset: consistently in all emitted files")
    p=sub.add_parser("export-tests",help="Export retained suites as individual Python files and an ID index")
    p.add_argument("--input",required=True);p.add_argument("--out",required=True)
    p=sub.add_parser("initial",help="Initial test generation using requirements and signature only");add_pipeline_args(p)
    p=sub.add_parser("rank",help="Select one representative per task");add_pipeline_args(p);p.add_argument("--candidates",required=True);add_rank_args(p)
    p=sub.add_parser("context",help="Context synthesis (S-CGF)");add_pipeline_args(p)
    p=sub.add_parser("scenarios",help="Abstract requirement-level scenario generation");add_pipeline_args(p);p.add_argument("--representatives",required=True);p.add_argument("--contexts",required=True)
    p=sub.add_parser("instantiate",help="Scenario-based pytest generation");add_pipeline_args(p);p.add_argument("--representatives",required=True);p.add_argument("--contexts",required=True);p.add_argument("--scenarios",required=True)
    p=sub.add_parser("validate",help="Static check, V1-V7 validation, bounded repair");add_pipeline_args(p);p.add_argument("--candidates",help="Candidates with task IDs, Scenarios and Testcases; defaults to --input")
    p=sub.add_parser("run",help="Complete function-level generation and validation; optional offline evaluation");add_pipeline_args(p);add_rank_args(p);p.add_argument("--representatives",help="Reuse already-ranked representatives instead of generating/ranking initial tests");p.add_argument("--evaluate",action="store_true")
    p=sub.add_parser("evaluate",help="Offline mutation evaluation; no LLM calls");p.add_argument("--input",required=True,help="Test candidates with stable IDs");p.add_argument("--out",required=True);add_eval_args(p)
    p=sub.add_parser("mutate",help="Generate evaluation mutants using repository V3 operators");p.add_argument("--references",required=True);p.add_argument("--dataset",choices=["HumanEval","MBPP","LeetCode"]);p.add_argument("--cap",type=int,help="Retained upper bound per task (default 15 HE/MBPP, 40 LeetCode)");p.add_argument("--out",required=True)
    p=sub.add_parser("ranking-pool",help="Create disjoint supplementary ranking pool from reference and evaluation mutant sources");p.add_argument("--references",required=True);p.add_argument("--evaluation-mutants",required=True);p.add_argument("--cap",type=int,default=10);p.add_argument("--seed",type=int,default=42);p.add_argument("--out",required=True)
    p=sub.add_parser("upstream",help="Run specific repository legacy/research scripts with their native flags");p.add_argument("script",choices=sorted(UPSTREAM));p.add_argument("--accept-execution-risk",action="store_true");p.add_argument("script_args",nargs=argparse.REMAINDER)
    return root.parse_args(argv)

def doctor(a):
    c=config(a.config)
    print("TestCopilot",__version__,"Python",sys.version.split()[0])
    for name in ("pytest","coverage","radon","pandas","openpyxl","requests","sentence_transformers","transformers","torch"):
        print(f"{name}: {'available' if importlib.util.find_spec(name) else 'not installed (optional extra)'}")
    for role in ("generation","validation","repair"):
        m=c[role];env={"api":"DEEPSEEK_API_KEY","local":"DEEPSEEK_LOCAL_API_KEY","openai":"OPENAI_API_KEY"}[m["backend"]]
        print(f"{role}: {m['backend']} / {m['model']}; {env}: {'set' if os.getenv(env) else 'not set'}")
    print("No endpoint contacted. Model availability is not verified.")

def main(argv=None):
    a=parse(argv)
    try:
        if a.command=="doctor":doctor(a);return 0
        if a.command=="self-test":
            from .selftest import run
            return run()
        if a.command=="upstream":
            rest=a.script_args
            if rest and rest[0]=="--":rest=rest[1:]
            # argparse REMAINDER captures options following script; acknowledge here too.
            ack=a.accept_execution_risk or "--accept-execution-risk" in rest
            rest=[v for v in rest if v!="--accept-execution-risk"]
            if rest and rest[0]=="--":rest=rest[1:]
            if a.script not in ("gpt-validation","deepseek-validation","legacy-scenarios","real-generate") and "--help" not in rest and "-h" not in rest and "--manifest-only" not in rest and not ack:
                raise ValueError("This upstream script may execute tests; pass --accept-execution-risk in a disposable environment")
            return subprocess.call([sys.executable,"-m","testcopilot.upstream."+UPSTREAM[a.script],*rest])
        if hasattr(a,"jobs") and (a.jobs<1 or a.exec_timeout<1):raise ValueError("jobs and timeout must be positive")
        c=config(getattr(a,"config",None)) if a.command in STAGES+("run","prepare") else None
        path_inputs=[getattr(a,key,None) for key in ("input","config","references","evaluation_mutants","ranking_mutants","candidates","representatives","contexts","scenarios")]
        out=fresh(a.out)
        provenance(out,a,c,path_inputs)
        if a.command=="import-data":import_data(a,out);return 0
        if a.command=="export-tests":export_tests(a,out);return 0
        if a.command=="mutate":
            if a.cap is not None and a.cap<1:raise ValueError("cap must be positive")
            mutate(a,out);return 0
        if a.command=="ranking-pool":
            if a.cap<1:raise ValueError("cap must be positive")
            refs=io.reference_map(a.references);final=io.mutant_map(a.evaluation_mutants,refs)
            rank,manifest,totals=pools.build_pool(refs,final,a.cap,a.seed)
            save(out,"ranking_mutants",rank);save(out,"ranking_generation_manifest",manifest);save(out,"pool_accounting",totals);return 0
        if a.command=="evaluate":run_eval(a,out,io.read(a.input));return 0
        ts=tasks(a)
        save(out,"tasks",ts)
        if a.command=="prepare" or a.dry_run:
            print(f"Prepared {len(ts)} tasks. No model requests or test execution.");return 0
        if a.command=="rank":
            select_representatives(ts,io.read(a.candidates),a,out);return 0
        allow_model(a)
        if a.command=="validate":
            do_validate(ts,io.read(a.candidates or a.input),c,out);return 0
        g=make_generator(c,out)
        if a.command=="initial":do_initial(ts,g,out);return 0
        if a.command=="context":do_context(ts,g,out);return 0
        if a.command=="scenarios":do_scenarios(ts,g,load_reps(ts,a.representatives),io.read(a.contexts),out);return 0
        if a.command=="instantiate":do_instantiate(ts,g,load_reps(ts,a.representatives),io.read(a.contexts),io.read(a.scenarios),out);return 0
        # Only run the stages needed; all intermediate files remain inspectable.
        if a.evaluate:
            require_execution(a)
            if not a.references or not a.evaluation_mutants:raise ValueError("--evaluate requires reference and mutant files")
        if a.representatives:
            reps=load_reps(ts,a.representatives);save(out,"representatives",reps)
        else:
            if a.ranking=="oracle":
                require_execution(a)
                if not all((a.references,a.ranking_mutants,a.evaluation_mutants)):raise ValueError("Missing oracle ranking inputs")
            reps=select_representatives(ts,do_initial(ts,g,out),a,out)
        contexts=do_context(ts,g,out)
        scenarios=do_scenarios(ts,g,reps,contexts,out)
        generated=do_instantiate(ts,g,reps,contexts,scenarios,out)
        final=do_validate(ts,generated,c,out)
        if a.evaluate:run_eval(a,out/"offline_evaluation",final,[io.uid(t) for t in ts])
        print(f"Completed {len(ts)} tasks; retained {sum(r['Retained'] for r in final)}; outputs: {out}")
        return 0
    except (ValueError,OSError,ImportError,KeyError,refinement.ModelError,SyntaxError) as e:
        print("testcopilot:",str(e),file=sys.stderr);return 2

if __name__=="__main__":
    raise SystemExit(main())
