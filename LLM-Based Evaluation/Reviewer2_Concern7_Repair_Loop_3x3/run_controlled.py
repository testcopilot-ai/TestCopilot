#!/usr/bin/env python3
"""Prospective matched three-temperature, three-repair-budget experiment for TestCopilot.

Reuses ONLY requirements, public signatures, scenarios and pre-repair candidates
from the strictly isolated arms of the completed isolation runs. Generation and
evaluation are separate phases. No historical Table XII reconstruction.
"""
from __future__ import annotations
import argparse, ast, csv, hashlib, itertools, json, os, random, subprocess, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest
from protocol.refinement import Task, process, http_client, input_problem, ModelError, signature, pack
from protocol.io import read, write, obj, sha, uid, index, reference_map, mutant_map
from protocol.evaluation import evaluate_task, run_suite

HERE=Path(__file__).resolve().parent
DATASETS={"HumanEval":("reviewer2_isolation_humaneval_164",164,1137),
          "MBPP":("reviewer2_isolation_mbpp_151",151,576),
          "LeetCode":("reviewer2_isolation_210",210,2811)}
# Cross temperature with repair cap. Each cap is a stopping point on a
# shared trajectory; neither the cap nor offline metrics enter model prompts.
TEMPERATURES={"Normal":0.0,"Standard":1.0,"Stochastic":2.0}
CAPS=(1,2,3)
M_FIXED=800
ARMS={f"{label}_R{cap}":(T,M_FIXED,cap) for label,T in TEMPERATURES.items() for cap in CAPS}
FAMILIES={**{f"temperature_fixed_R{cap}":[f"{x}_R{cap}" for x in TEMPERATURES] for cap in CAPS},
          **{f"repair_budget_fixed_{x}":[f"{x}_R{cap}" for cap in CAPS] for x in TEMPERATURES}}
SEED=42
PROTOCOL="reviewer2-comment7-repair-loop-temperature-budget-3x3-v1"

def filehash(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):
    return sha(pack(v))
def save_json(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(p)
def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))
def append(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("a",encoding="utf-8") as f:f.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+"\n")

def public_name(ref,decl):
    name,_=signature(decl)
    tree=ast.parse(ref)
    if not any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name for n in ast.walk(tree)):
        raise ValueError("Public signature not found in paired reference")
    return name

def source_body(ref,name):
    nodes=[n for n in ast.walk(ast.parse(ref)) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name]
    if len(nodes)!=1: return ""
    b=nodes[0].body
    if b and isinstance(b[0],ast.Expr) and isinstance(b[0].value,ast.Constant) and isinstance(b[0].value.value,str):b=b[1:]
    return "\n".join(ast.unparse(n) for n in b) if len(b)>1 else ""

def prepare(a):
    selected=[]; refs_out=[]; muts_out=[]; provenance=[]; availability=[]
    for ds,(folder,total,nmut) in DATASETS.items():
        root=a.root/folder
        paths={k:root/p for k,p in {"tasks":"tasks.jsonl","before":"nonoracle/all_tasks.jsonl",
                    "refs":"pool/references.jsonl","mutants":"pool/heldout_mutants.jsonl",
                    "freeze":"nonoracle/generation_frozen.json"}.items()}
        for p in paths.values():
            if not p.is_file():raise ValueError("Missing earlier isolation artifact: "+str(p))
        task=index(read(paths["tasks"])); prior_rows=read(paths["before"]); old=index(prior_rows)
        if load_json(paths["freeze"]).get("results_sha256")!=digest(prior_rows):
            raise ValueError(f"{ds}: prior isolated arm freeze hash mismatch")
        rawrefs=index(read(paths["refs"])); refs=reference_map(paths["refs"]); muts=mutant_map(paths["mutants"],refs)
        if len(task)!=total or set(task)!=set(old) or set(task)!=set(refs):
            raise ValueError(f"{ds}: full roster mismatch")
        if sum(map(len,muts.values()))!=nmut:
            raise ValueError(f"{ds}: held-out pool count differs from documented {nmut}")
        for k,r in rawrefs.items():
            if r.get("reference_sha256")!=sha(refs[k]):raise ValueError(f"{ds}/{k}: missing or wrong reference hash")
            for m in muts[k]:
                if m.get("reference_sha256")!=sha(refs[k]):raise ValueError(f"{ds}/{k}: wrong mutant reference hash")
        count=total if a.limit_per_dataset==0 else min(a.limit_per_dataset,total)
        # Random sample from entire documented task roster, irrespective of availability or prior results.
        roster=random.Random(SEED).sample(sorted(task),count)
        statuses=[]
        for k in roster:
            t=task[k];before=old[k]
            r=t["Functional_Requirement"];m=t["Method_Signature"]
            s=json.dumps(before.get("scenarios",[]),ensure_ascii=False) if before.get("scenarios") else ""
            test=before.get("before") or ""
            target=public_name(refs[k],m)
            q=Task(k,r,m,s,test)
            issue=input_problem(q)
            if not issue and (refs[k].strip() in pack({"r":r,"m":m,"s":s,"t":test}) or
                              refs[k].strip() in "\n".join((r,m,s,test))):
                issue="Reference source appears in projected input"
            body=source_body(refs[k],target)
            if not issue and body and len(body)>35 and any(body in x for x in (r,s,test)):
                issue="Exact multi-statement reference body present in projected input"
            if not issue:
                statuses.append("READY")
            else:
                statuses.append("UPSTREAM_UNAVAILABLE")
            selected.append(dict(dataset=ds,task_id=k,target=target,r=r,m=m,s=s,t=test,
                                 input_status=statuses[-1],input_issue=issue,
                                 input_sha256=digest({"r":r,"m":m,"s":s,"t":test}),
                                 reference_sha256=sha(refs[k]),
                                 mutant_set_hash=digest(sorted((x["mutant_id"],x["mutant_sha256"]) for x in muts[k]))))
            refs_out.append(dict(dataset=ds,Dataset_ID=k,reference=refs[k],reference_sha256=sha(refs[k])))
            muts_out.extend(dict(x,dataset=ds,Dataset_ID=k) for x in muts[k])
        availability.append(dict(dataset=ds,full_roster=total,assigned=count,
                                 shared_input_ready=statuses.count("READY"),
                                 upstream_unavailable=statuses.count("UPSTREAM_UNAVAILABLE"),
                                 assigned_nonempty_mutant_pools=sum(bool(muts[k]) for k in roster)))
        provenance.append(dict(dataset=ds,files={k:{"path":str(p),"sha256":filehash(p)} for k,p in paths.items()}))
    # Namespace by dataset, so overlapping problem numbers across benchmarks cannot collide.
    trajectory_order=[(q["dataset"],q["task_id"],label) for q in selected for label in TEMPERATURES]
    random.Random(SEED).shuffle(trajectory_order)
    order=[(ds,k,f"{label}_R{cap}") for ds,k,label in trajectory_order for cap in CAPS]
    manifest=dict(protocol=PROTOCOL,model=a.model,backend="api",seed=SEED,
                  sample_policy="random from full roster before new outcomes; no replacements",
                  scope="validation and repair only; frozen strictly isolated upstream candidates",
                  arms=ARMS,families=FAMILIES,max_repairs=3,exec_timeout=a.exec_timeout,
                  trajectory_order=trajectory_order, temperatures=TEMPERATURES, fixed_max_tokens=M_FIXED,
                  repair_caps=CAPS, cap_policy="shared prefixes of one max-3 trajectory per task and temperature; the cap is not supplied to model",
                  metrics="MS conditional on reference-passing, with inconclusive mutants retained in attempted denominator; also all-assigned observed fault-detection yield",
                  source_files=provenance,order=order,
                  input_hash=digest(selected),reference_hash=digest(refs_out),mutant_hash=digest(muts_out),
                  module_hashes={str(p.relative_to(HERE)):filehash(p) for p in [HERE/"run_controlled.py",*(HERE/"protocol").glob("*.py")]})
    if not any(x["shared_input_ready"] for x in availability):
        raise ValueError("No ready frozen inputs in selected roster; inspect prior isolation data.")
    a.out.mkdir(parents=True,exist_ok=False)
    write(a.out/"tasks.jsonl",selected)
    write(a.out/"pool"/"references.jsonl",refs_out);write(a.out/"pool"/"mutants.jsonl",muts_out)
    write(a.out/"input_accounting.csv",availability);save_json(a.out/"manifest.json",manifest)
    upper=7*len(TEMPERATURES)*sum(x["shared_input_ready"] for x in availability)
    print(pd.DataFrame(availability).to_string(index=False))
    print("Maximum new logical LLM calls (4 validations + 3 repairs per ready task/temperature trajectory):",upper)
    print("Assigned trajectories:",len(trajectory_order),"task-setting outcomes:",len(order))
    print("Prepared only; no API calls or generated-code execution.")

def load_plan(out,need_pool=False):
    m=load_json(out/"manifest.json");t=read(out/"tasks.jsonl")
    if m["protocol"]!=PROTOCOL or digest(t)!=m["input_hash"]:raise ValueError("Prepared plan changed")
    for p,h in m["module_hashes"].items():
        if filehash(HERE/p)!=h:raise ValueError("Protocol code changed since preparation: "+p)
    if need_pool:
        refs=read(out/"pool"/"references.jsonl");muts=read(out/"pool"/"mutants.jsonl")
        if digest(refs)!=m["reference_hash"] or digest(muts)!=m["mutant_hash"]:
            raise ValueError("Frozen pool changed")
        return m,t,refs,muts
    return m,t

def generate(a):
    if not a.allow_model_calls:raise ValueError("Generation requires explicit --allow-model-calls; it incurs API charges.")
    m,t=load_plan(a.out);lookup={(q["dataset"],q["task_id"]):q for q in t}
    if (a.out/"generation_complete.json").exists():
        print("Generation is already frozen. Use --phase evaluate.");return
    results=[]
    for ds,k,label in m["trajectory_order"]:
        q=lookup[ds,k];T=m["temperatures"][label];M=m["fixed_max_tokens"]
        path=a.out/"generation"/ds/k/label
        checkpoint=path/"result.json"
        if checkpoint.exists():
            rec=load_json(checkpoint)
            if rec["input_sha256"]!=q["input_sha256"] or rec["temperature_setting"]!=label:
                raise ValueError("Mismatched checkpoint")
            if rec["snapshots_sha256"]!=digest(rec["snapshots"]):
                raise ValueError("Changed trajectory checkpoint")
        elif q["input_status"]!="READY":
            snapshot=dict(Status="UPSTREAM_UNAVAILABLE",Retained=False,
                          Fixed_Testcases="",Evaluation=q["input_issue"],Validation_Calls=0,
                          Repair_Attempts=0,Model_Reported="[]",logical_requests=0)
            snaps={str(cap):snapshot.copy() for cap in CAPS}
            rec=dict(dataset=ds,task_id=k,temperature_setting=label,input_sha256=q["input_sha256"],
                     snapshots=snaps,snapshots_sha256=digest(snaps),trajectory_logical_requests=0)
            save_json(checkpoint,rec)
        else:
            args=SimpleNamespace(backend="api",model=m["model"],temperature=T,max_tokens=M,
                      max_retries=m["max_repairs"],timeout=a.api_timeout,sleep=a.sleep)
            send=http_client(args);counter=[0]
            def traced(body):
                counter[0]+=1;req=json.loads(body)
                if (req.get("temperature")!=T or req.get("max_tokens")!=M or req.get("model")!=m["model"]
                        or req.get("thinking")!={"type":"disabled"}):
                    raise ValueError("Wrong decoding request budget")
                fields=json.loads(req["messages"][1]["content"])
                if set(fields) not in ({"r","m","s","t"},{"r","m","s","t","fb_s","fb_v","k"}):
                    raise ValueError("Unexpected prompt fields")
                if fields["r"]!=q["r"] or fields["m"]!=q["m"] or fields["s"]!=q["s"]:
                    raise ValueError("Prompt source changed across arms")
                # Independently cache each temperature trajectory and call position.
                p=path/"requests"/f"{counter[0]:03d}.json";h=sha(body)
                if p.exists():
                    cached=load_json(p)
                    if cached["request_sha256"]!=h:raise ValueError("Changed request on resume")
                    if cached["status"]=="MODEL_ERROR":raise ModelError(cached["error"])
                    if cached["response_sha256"]!=sha(cached["response"]):raise ValueError("Changed response")
                    return cached["response"],cached["reported_model"]
                append(path/"api_attempts.jsonl",dict(event="attempt",request_sha256=h,call=counter[0]))
                try:
                    text,reported=send(body)
                except ModelError as e:
                    save_json(p,dict(status="MODEL_ERROR",request_sha256=h,request=req,error=str(e),usage=getattr(send,"last_usage",None)))
                    raise
                except ValueError as e:
                    append(path/"api_attempts.jsonl",dict(event="fatal_error",request_sha256=h,error=str(e)))
                    raise
                save_json(p,dict(status="COMPLETED",request_sha256=h,request=req,response=text,
                           response_sha256=sha(text),reported_model=reported,usage=getattr(send,"last_usage",None)))
                return text,reported
            snaps={}
            def remember(cap, value):
                snaps[str(cap)]=dict(value,logical_requests=counter[0])
            value=process(Task(k,q["r"],q["m"],q["s"],q["t"]),args,traced,
                          on_budget_checkpoint=remember)
            # Terminal early PASS, INVALID_INPUT or MODEL_ERROR also terminates
            # every not-yet-saved larger cap. Earlier snapshots remain untouched.
            for cap in CAPS:
                if str(cap) not in snaps:
                    remember(cap,value)
            rec=dict(dataset=ds,task_id=k,temperature_setting=label,input_sha256=q["input_sha256"],
                     snapshots=snaps,snapshots_sha256=digest(snaps),trajectory_logical_requests=counter[0])
            save_json(checkpoint,rec)
        results.append(rec)
        print(ds,k,label,[(cap,rec["snapshots"][str(cap)]["Status"]) for cap in CAPS],flush=True)
    if len(results)!=len(m["trajectory_order"]):raise RuntimeError("Incomplete generation")
    rows=[]; trajectory_rows=[]
    for r in results:
        ds,k,label=r["dataset"],r["task_id"],r["temperature_setting"]
        requests=sorted((a.out/"generation"/ds/k/label/"requests").glob("*.json"))
        payloads=[load_json(p) for p in requests]
        if len(payloads)!=r["trajectory_logical_requests"]:
            raise ValueError("Missing or unexpected request checkpoints")
        if set(r["snapshots"])!={str(cap) for cap in CAPS}:
            raise ValueError("Missing cap snapshot")
        for cap in CAPS:
            arm=f"{label}_R{cap}"; v=r["snapshots"][str(cap)]
            T,M,planned_cap=m["arms"][arm]
            if cap!=planned_cap or v["Repair_Attempts"]>cap:
                raise ValueError("Repair-budget mismatch")
            n=v["logical_requests"]
            if not 0<=n<=min(2*cap+1,len(payloads)):
                raise ValueError("Prefix request-budget mismatch")
            prefix=payloads[:n];usage=Counter()
            for x in prefix:
                for name in ("prompt_tokens","completion_tokens","total_tokens"):
                    if isinstance((x.get("usage") or {}).get(name),int):usage[name]+=x["usage"][name]
            rows.append(dict(dataset=ds,task_id=k,arm=arm,temperature_setting=label,temperature=T,max_tokens=M,max_repairs=cap,
                input_sha256=r["input_sha256"],status=v["Status"],retained=bool(v["Retained"]),
                test=v.get("Fixed_Testcases",""),validation_calls=v.get("Validation_Calls",0),repair_calls=v.get("Repair_Attempts",0),
                logical_requests=n,requests_with_usage=sum(bool(x.get("usage")) for x in prefix),
                allocated_max_completion_tokens=(2*cap+1)*M if lookup[ds,k]["input_status"]=="READY" else 0,
                prompt_tokens=usage["prompt_tokens"],completion_tokens=usage["completion_tokens"],total_tokens=usage["total_tokens"],
                models_reported=v.get("Model_Reported","[]")))
        # Count actual shared trajectories once, not each prefix budget.
        last=rows[-1]
        if last["logical_requests"]!=len(payloads):raise ValueError("Incomplete final budget")
        trajectory_rows.append({k:v for k,v in last.items() if k not in ("test","arm")})
    if len(rows)!=len(m["order"]):raise RuntimeError("Missing frozen cap outcomes")
    write(a.out/"frozen_final_tests.jsonl",rows)
    write(a.out/"call_accounting.csv",[{k:v for k,v in r.items() if k!="test"} for r in rows])
    write(a.out/"trajectory_call_accounting.csv",trajectory_rows)
    save_json(a.out/"generation_complete.json",{"frozen_hash":digest(rows),"rows":len(rows),"trajectories":len(trajectory_rows),
        "logical_requests":sum(r["logical_requests"] for r in trajectory_rows)})
    print("All nine settings frozen. No further model calls are needed.")

def check_runtime():
    """Verify the actual isolated pytest subprocess before evaluating user tests."""
    probe=subprocess.run([sys.executable,"-I","-c","import pytest; print(pytest.__version__)"],
                         capture_output=True,text=True,timeout=30)
    if probe.returncode:
        raise ValueError("pytest is not available in the isolated interpreter. Install with python -m pip install pytest sortedcontainers.")
    ref="def toy(x):\n    return x+1\n"
    mutant="def toy(x):\n    return x-1\n"
    test="from solution import toy\ndef test_toy():\n    assert toy(2)==3\n"
    row, outcomes, cases=evaluate_task("toy",test,ref,[dict(code=mutant,mutant_id="toy-m",mutant_sha256=sha(mutant))],
                                     "pytest",30,jobs=1,prefilter_reference=True,target="toy")
    if not row["reference_suite_pass"] or row["killed"]!=1 or row["MS"]!=100:
        raise ValueError("Execution smoke test failed: "+json.dumps(dict(row=row,mutants=outcomes,case_outcomes=cases)))
    print("PYTEST SMOKE TEST PASSED; reference PASS; mutant KILLED; MS=100% on synthetic task only.")

def evaluate(a):
    if not a.allow_test_execution:raise ValueError("Run in a disposable network-restricted environment, then use --allow-test-execution.")
    check_runtime()
    m,t,rr,mm=load_plan(a.out,True)
    if not (a.out/"generation_complete.json").is_file():raise ValueError("Freeze all generation arms first")
    frozen=read(a.out/"frozen_final_tests.jsonl")
    if digest(frozen)!=load_json(a.out/"generation_complete.json")["frozen_hash"]:raise ValueError("Frozen final tests changed")
    lookup={(q["dataset"],q["task_id"]):q for q in t};refs={(r["dataset"],uid(r)):r["reference"] for r in rr}
    mutants={key:[] for key in refs}
    for r in mm:mutants[r["dataset"],uid(r)].append(r)
    def one(x, shared):
        ds,k,arm=x["dataset"],x["task_id"],x["arm"];key=(ds,k);q=lookup[key]
        p=a.out/"evaluation"/ds/k/(arm+".json")
        dep=digest({"frozen":x,"pool":q["mutant_set_hash"],"reference":q["reference_sha256"],"timeout":m["exec_timeout"]})
        suite_hash=sha(x["test"]) if x["retained"] and x["test"] else None
        if p.exists():
            rec=load_json(p)
            if rec["dependencies"]!=dep:raise ValueError("Changed evaluation checkpoint")
            if suite_hash is not None:shared.setdefault(suite_hash,rec)
            return rec
        base=dict(dataset=ds,task_id=k,configuration=arm,mutant_set_hash=q["mutant_set_hash"],source_status=x["status"],
                  pool_size=len(mutants[key]),retained=x["retained"],reference_sha256=q["reference_sha256"],
                  temperature_setting=x["temperature_setting"],temperature=x["temperature"],max_tokens=x["max_tokens"],max_repairs=x["max_repairs"])
        if not x["retained"] or not x["test"]:
            row=dict(base,reference_run_status="DISCARDED_OR_UNAVAILABLE",reference_suite_pass=False,
                     MS=None,MS_resolved=None,killed=0,survived=0,inconclusive_MS_eligible=0,attempted_mutants=0)
            mout=[];cases=[]
        elif suite_hash in shared:
            prior=shared[suite_hash]
            row=dict(prior["row"],**base)
            row["execution_reused_from"]=prior["row"]["configuration"]
            mout=prior["mutants"];cases=prior["cases"]
        else:
            row,mout,cases=evaluate_task(k,x["test"],refs[key],mutants[key],"pytest",
                          m["exec_timeout"],jobs=1,prefilter_reference=True,target=q["target"])
            row.update(base)
            row["execution_reused_from"]=""
        if row["reference_suite_pass"] and row["attempted_mutants"]!=len(mutants[key]):
            raise ValueError("Reference-eligible mutant accounting mismatch")
        if row["attempted_mutants"] != row["killed"]+row["survived"]+row["inconclusive_MS_eligible"]:
            raise ValueError("Mutant outcome accounting mismatch")
        row["fault_detection_yield"]=int(row["killed"]>0 and row["reference_suite_pass"])
        row["mutation_score"]=None if row["MS"] is None else row["MS"]/100
        row["not_attempted_mutants"]=row["pool_size"]-row["attempted_mutants"]
        # FAR not evaluated: mutants are intentionally skipped for reference-ineligible tasks.
        for field in ("FAR","T_fail","T_false","paired_failing_events","paired_false_alarm_events"):row.pop(field,None)
        rec=dict(dependencies=dep,row=row,mutants=mout,cases=cases)
        save_json(p,rec)
        if suite_hash is not None:shared.setdefault(suite_hash,rec)
        print(ds,k,arm,"MS",row["mutation_score"],"yield",row["fault_detection_yield"],flush=True)
        return rec
    groups={}
    for x in frozen:groups.setdefault((x["dataset"],x["task_id"]),[]).append(x)
    def task_group(xs):
        shared={}
        return [one(x,shared) for x in xs]
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        records=[r for group in ex.map(task_group,groups.values()) for r in group]
    rows=[x["row"] for x in records]
    write(a.out/"per_task_ms.csv",rows)
    write(a.out/"mutant_outcomes.csv",[dict(v,dataset=r["row"]["dataset"],configuration=r["row"]["configuration"]) for r in records for v in r["mutants"]])
    write(a.out/"case_outcomes.csv",[dict(v,dataset=r["row"]["dataset"],configuration=r["row"]["configuration"]) for r in records for v in r["cases"]])
    save_json(a.out/"evaluation_complete.json",{"rows":len(rows),"per_task_sha256":filehash(a.out/"per_task_ms.csv"),
        "python":sys.version,"engine":"pytest","timeout":m["exec_timeout"],"jobs":a.jobs,"far_evaluated":False})
    stats(a)

def holm(rows,field):
    ready=[r for r in rows if r.get(field) is not None and np.isfinite(r[field])]
    ready.sort(key=lambda r:r[field])
    prev=0.
    for j,r in enumerate(ready):
        prev=min(1.,max(prev,(len(rows)-j)*r[field]))
        r[field+"_holm"]=prev

def vd(x,y):
    y=np.sort(y)
    return float((np.searchsorted(y,x,side="left")+np.searchsorted(y,x,side="right")).sum()/(2*len(x)*len(y)))

def paired_ci(x,y,seed=42):
    delta=np.asarray(x)-np.asarray(y)
    if not len(delta):return None,None,None
    rng=np.random.default_rng(seed)
    boot=np.mean(delta[rng.integers(0,len(delta),(10000,len(delta)))],axis=1)
    return float(delta.mean()),float(np.quantile(boot,.025)),float(np.quantile(boot,.975))

def wp(x,y):
    if len(x)<2:return None
    d=np.round(np.asarray(x)-np.asarray(y),12)
    if np.all(d==0):return 1.
    return float(wilcoxon(d,zero_method="wilcox",alternative="two-sided").pvalue)

def stats(a):
    m,t=load_plan(a.out)
    check=load_json(a.out/"evaluation_complete.json")
    if check["per_task_sha256"]!=filehash(a.out/"per_task_ms.csv"):raise ValueError("Edited evaluation data")
    d=pd.read_csv(a.out/"per_task_ms.csv",dtype={"task_id":str})
    if len(d)!=len(m["order"]) or d.duplicated(["dataset","task_id","configuration"]).any():
        raise ValueError("Missing/duplicate task outcomes")
    expected=set(map(tuple,m["order"]))
    if set(map(tuple,d[["dataset","task_id","configuration"]].values))!=expected:
        raise ValueError("Outcome roster differs from precommitted roster")
    frozen=pd.read_csv(a.out/"call_accounting.csv",dtype={"task_id":str})
    rows=[];pairs=[]
    for ds in DATASETS:
        g=d[d.dataset.eq(ds)]
        for arm,(T,M,cap) in ARMS.items():
            h=g[g.configuration.eq(arm)];v=h.mutation_score.dropna()
            usage=frozen[frozen.dataset.eq(ds)&frozen.arm.eq(arm)]
            rows.append(dict(dataset=ds,configuration=arm,temperature_setting=arm.rsplit("_R",1)[0],temperature=T,max_tokens=M,max_repairs=cap,
                assigned_tasks=len(h),retained_tasks=int(h.retained.sum()),
                retention_pct=100*float(h.retained.mean()),
                initial_pass_tasks=int((usage.retained & usage.repair_calls.eq(0)).sum()),
                repair_triggered_tasks=int(usage.repair_calls.gt(0).sum()),
                repaired_success_tasks=int((usage.retained & usage.repair_calls.gt(0)).sum()),
                repair_success_pct_among_triggered=100*float((usage.retained & usage.repair_calls.gt(0)).sum())/int(usage.repair_calls.gt(0).sum()) if usage.repair_calls.gt(0).any() else None,
                newly_accepted_at_cap=int((usage.retained & usage.repair_calls.eq(cap)).sum()),
                reference_passing_tasks=int(h.reference_suite_pass.sum()),
                defined_ms_tasks=len(v),undefined_ms_tasks=len(h)-len(v),
                mean_ms_fraction=float(v.mean()) if len(v) else None,
                sample_sd_ms_fraction=float(v.std(ddof=1)) if len(v)>1 else None,
                observed_fault_detection_tasks=int(h.fault_detection_yield.sum()),
                observed_fault_detection_yield_pct=100*float(h.fault_detection_yield.mean()),
                attempted_mutants=int(h.attempted_mutants.sum()),killed=int(h.killed.sum()),
                survived=int(h.survived.sum()),inconclusive=int(h.inconclusive_MS_eligible.sum()),
                not_attempted=int(h.not_attempted_mutants.sum()),logical_requests=int(usage.logical_requests.sum()),
                requests_with_usage=int(usage.requests_with_usage.sum()),
                reported_total_tokens=int(usage.total_tokens.sum()),
                allocated_max_completion_tokens=int(usage.allocated_max_completion_tokens.sum()),
                validation_calls=int(usage.validation_calls.sum()),repair_calls=int(usage.repair_calls.sum()),
                reported_prompt_tokens=int(usage.prompt_tokens.sum()),reported_completion_tokens=int(usage.completion_tokens.sum()),
                model_errors=int(usage.status.eq("MODEL_ERROR").sum()),upstream_unavailable=int(usage.status.eq("UPSTREAM_UNAVAILABLE").sum())))
        for family,arms in FAMILIES.items():
            for b,c in itertools.combinations(arms,2):
                x=g[g.configuration.eq(b)].set_index("task_id")
                y=g[g.configuration.eq(c)].set_index("task_id")
                z=x.join(y,lsuffix="_a",rsuffix="_b",how="inner")
                if len(z)!=len(x) or len(z)!=len(y) or not z.mutant_set_hash_a.eq(z.mutant_set_hash_b).all():
                    raise ValueError("Paired task/pool identity mismatch")
                ms=z.dropna(subset=["mutation_score_a","mutation_score_b"])
                u=ms.mutation_score_a.to_numpy();v=ms.mutation_score_b.to_numpy()
                f=z.fault_detection_yield_a.to_numpy();h=z.fault_detection_yield_b.to_numpy()
                b1=int(((f==1)&(h==0)).sum());b2=int(((f==0)&(h==1)).sum())
                diff,lo,hi=paired_ci(u,v)
                fd,fl,fh=paired_ci(f,h)
                pairs.append(dict(dataset=ds,factor=family,comparison=f"{b} vs {c}",
                    assigned_pairs=len(z),common_defined_ms_pairs=len(ms),
                    paired_mean_ms_difference=diff,ms_difference_ci95_low=lo,ms_difference_ci95_high=hi,
                    ms_wilcoxon_p=wp(u,v),A12=vd(u,v) if len(u) else None,
                    first_only_observed_detection=b1,second_only_observed_detection=b2,
                    yield_difference_pp=100*fd,yield_ci95_low_pp=100*fl,yield_ci95_high_pp=100*fh,
                    yield_mcnemar_p=float(binomtest(b1,b1+b2,.5).pvalue) if b1+b2 else 1.))
    holm(pairs,"ms_wilcoxon_p");holm(pairs,"yield_mcnemar_p")
    s=pd.DataFrame(rows);p=pd.DataFrame(pairs)
    s.to_csv(a.out/"configuration_summary.csv",index=False,na_rep="")
    # Concise result file for checking all three repair budgets per temperature.
    display=s[["dataset","temperature_setting","temperature","max_tokens","max_repairs","assigned_tasks",
               "retained_tasks","retention_pct","initial_pass_tasks","repair_triggered_tasks","repaired_success_tasks","repair_success_pct_among_triggered","newly_accepted_at_cap","reference_passing_tasks","defined_ms_tasks","mean_ms_fraction",
               "observed_fault_detection_tasks","observed_fault_detection_yield_pct","repair_calls",
               "validation_calls","reported_total_tokens"]].copy()
    display["mean_ms_pct"]=100*display.pop("mean_ms_fraction")
    display.to_csv(a.out/"repair_loop_summary.csv",index=False,na_rep="")
    p.to_csv(a.out/"paired_statistics.csv",index=False,na_rep="")
    models=sorted({v for s in frozen.models_reported.fillna("[]") for v in json.loads(s)})
    save_json(a.out/"analysis_notes.json",dict(protocol=PROTOCOL,model_reported=models,
        model_consistency_warning=len(models)!=1,
        tested_pairs_per_endpoint=len(pairs),holm="one family of 54 planned contrasts across the three datasets and six within-factor series, separately for MS and observed yield; undefined contrasts retain their place in the planned family size",
        ms="conditional on passing all reference tests and nonempty mutant denominator; compare common-defined paired tasks only",
        yield_metric="all assigned tasks; no observed kill counted as observed non-success, not a confirmed fault-detection failure",
        effect_size="Vargha-Delaney A12: marginal dominance on common-defined paired cohorts",
        ci="paired percentile bootstrap, 10000 resamples, seed 42; descriptive unadjusted 95% intervals",
        limitations="shared pre-repair input; DeepSeek prospective study, not historical results or whole-pipeline sensitivity. One temperature trajectory per task; repair-cap comparisons share prefixes; no run-to-run variance claim. No equivalence claim. Prior upstream unavailability reported. Does not estimate the effect of changing token budget. No baseline inference unless separately supported. FAR not evaluated."))
    def fmt(v,nd=4):
        return "--" if v is None or pd.isna(v) else f"{v:.{nd}f}"
    def pval(v):
        if v is None or pd.isna(v):return "--"
        return f"{v:.3g}" if v>=.001 else "$<0.001$"
    lines=[r"\begin{table*}[t]",r"\centering",
           r"\caption{Repair-loop temperature and repair-budget sensitivity with a fixed output-token budget. MS is conditional on reference eligibility; yield is observed fault detection over all assigned tasks.}",
           r"\label{tab:controlled_decoding_results}",r"\small",
           r"\begin{adjustbox}{max width=\linewidth}",r"\begin{tabular}{llrrrrrrr}",
           r"\toprule",r"Dataset & Setting & $T$ & $M$ & $R_{\max}$ & Defined MS / Assigned & Mean MS & Sample SD & Yield (\%) \\",r"\midrule"]
    for ds in DATASETS:
        for i,r in enumerate(s[s.dataset.eq(ds)].itertuples()):
            lines.append(f"{ds if i==0 else ''} & {r.temperature_setting} & {r.temperature:g} & {r.max_tokens} & {r.max_repairs} & {r.defined_ms_tasks}/{r.assigned_tasks} & {fmt(r.mean_ms_fraction)} & {fmt(r.sample_sd_ms_fraction)} & {fmt(r.observed_fault_detection_yield_pct,2)} "+r"\\")
        lines.append(r"\midrule")
    lines=lines[:-1]+[r"\bottomrule",r"\end{tabular}",r"\end{adjustbox}",r"\end{table*}"]
    (a.out/"table_xii_controlled.tex").write_text("\n".join(lines)+"\n")
    pairlines=[r"\begin{table*}[t]",r"\centering",r"\caption{Paired repair-loop comparisons at fixed repair cap or fixed temperature. Holm adjustment is applied separately to each endpoint across datasets and contrasts.}",r"\label{tab:controlled_decoding_pairs}",r"\small",r"\begin{adjustbox}{max width=\linewidth}",r"\begin{tabular}{llrrrrrr}",r"\toprule",r"Dataset & Contrast & Assigned pairs & MS pairs & MS $p_{adj}$ & $A_{12}$ & Yield diff. (pp) & Yield $p_{adj}$ \\",r"\midrule"]
    for ds in DATASETS:
        for i,r in enumerate(p[p.dataset.eq(ds)].itertuples()):
            pairlines.append(f"{ds if i==0 else ''} & {r.comparison.replace('_', chr(92)+'_')} & {r.assigned_pairs} & {r.common_defined_ms_pairs} & {pval(getattr(r,'ms_wilcoxon_p_holm',None))} & {fmt(r.A12,3)} & {fmt(r.yield_difference_pp,2)} & {pval(r.yield_mcnemar_p_holm)} "+r"\\")
        pairlines.append(r"\midrule")
    pairlines=pairlines[:-1]+[r"\bottomrule",r"\end{tabular}",r"\end{adjustbox}",r"\end{table*}"]
    (a.out/"table_xii_pairwise.tex").write_text("\n".join(pairlines)+"\n")
    print(s.to_string(index=False))
    if len(models)!=1:print("WARNING: reported model identity missing or varies; investigate before reporting combined results.")
    print("Saved summaries, paired tests, effect sizes, CIs and LaTeX tables.")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase",required=True,choices=["prepare","generate","evaluate","summarize","smoke-test"])
    ap.add_argument("--root",type=Path,default=Path("."),help="ScenarioGenerated containing three prior isolation folders")
    ap.add_argument("--out",type=Path,default=Path("reviewer2_repair_loop_3x3_150"))
    ap.add_argument("--limit-per-dataset",type=int,default=50,help="0 = complete cohort; otherwise same random limit per dataset")
    ap.add_argument("--model",default="deepseek-flash")
    ap.add_argument("--api-timeout",type=float,default=120)
    ap.add_argument("--exec-timeout",type=float,default=10)
    ap.add_argument("--sleep",type=float,default=0.2)
    ap.add_argument("--jobs",type=int,default=4)
    ap.add_argument("--allow-model-calls",action="store_true")
    ap.add_argument("--allow-test-execution",action="store_true")
    a=ap.parse_args()
    if a.limit_per_dataset<0 or min(a.api_timeout,a.exec_timeout,a.jobs)<=0 or a.sleep<0:ap.error("Invalid limits")
    if a.phase=="smoke-test":
        check_runtime(); return
    {"prepare":prepare,"generate":generate,"evaluate":evaluate,"summarize":stats}[a.phase](a)
if __name__=="__main__":
    main()
