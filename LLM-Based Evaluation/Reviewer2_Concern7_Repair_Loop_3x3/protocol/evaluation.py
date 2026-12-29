"""Offline evaluator: no model client or prompts. Fixed inputs and explicit missingness."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import tempfile
import subprocess
import os
import sys
import signal
import json
import xml.etree.ElementTree as ET
from statistics import mean
from .io import write, obj, uid, sha, index, test_text

WORKER=Path(__file__).with_name("worker.py").resolve()

def parse_junit(path):
    results={}
    for case in ET.parse(path).getroot().iter("testcase"):
        tag=case.attrib.get("classname","")+"::"+case.attrib.get("name","")
        if tag in results:
            raise ValueError("Repeated pytest case ID")
        status="PASS"; detail=""
        for child,st in [("error","ERROR"),("skipped","SKIP"),("failure","FAIL")]:
            x=case.find(child)
            if x is not None:
                status=st;detail=x.get("message","")[:500];break
        results[tag]={"status":status,"detail":detail}
    return results

def run_suite(code, test, engine="pytest", timeout=5, cov=False, target=""):
    """Timeout and collection/setup errors are separate from test failures."""
    if not test.strip():
        return {"run_status":"NO_TEST","cases":{}}
    if engine not in ("pytest","literal"):
        raise ValueError("Unknown execution engine")
    if cov and engine!="pytest":
        raise ValueError("Coverage requires pytest engine")
    try:
        compile(code,"solution.py","exec");compile(test,"test_candidate.py","exec")
    except (SyntaxError,ValueError) as e:
        return {"run_status":"SYNTAX_ERROR","cases":{},"detail":str(e)[:500]}
    with tempfile.TemporaryDirectory(prefix="testcopilot-") as d:
        p=Path(d)
        (p/"solution.py").write_text(code,encoding="utf-8")
        (p/"test_candidate.py").write_text(test,encoding="utf-8")
        # No API keys, external Python paths, pytest plugins or proxy credentials.
        # This is process isolation, not a security sandbox.
        env={"PATH":os.environ.get("PATH",""),"HOME":d,"TMPDIR":d,
             "TEMP":d,"TMP":d,"PYTEST_DISABLE_PLUGIN_AUTOLOAD":"1","LANG":"C.UTF-8","AUDIT_TARGET":target}
        if os.name=="nt" and "SYSTEMROOT" in os.environ:env["SYSTEMROOT"]=os.environ["SYSTEMROOT"]
        with (p/"worker.log").open("wb") as log:
            proc=subprocess.Popen([sys.executable,"-I",str(WORKER),engine,"coverage" if cov else "no-coverage"],cwd=d,env=env,
                                  stdout=log,stderr=subprocess.STDOUT,start_new_session=(os.name=="posix"))
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                if os.name=="posix":os.killpg(proc.pid,signal.SIGKILL)
                else:proc.kill()
                proc.wait()
                return {"run_status":"TIMEOUT","cases":{}}
        logfile=(p/"worker.log")
        with logfile.open("rb") as f:tail=f.read(2000).decode(errors="replace")
        try:
            if engine=="literal" and proc.returncode==0:
                cases=json.loads((p/"literal_outcomes.json").read_text())
            elif engine=="pytest" and proc.returncode in (0,1):
                cases=parse_junit(p/"outcomes.xml")
            else:
                return {"run_status":"HARNESS_ERROR","cases":{},"detail":tail}
        except (OSError,ValueError,ET.ParseError) as e:
            return {"run_status":"HARNESS_ERROR","cases":{},"detail":str(e)+" | "+tail}
        if not cases:
            return {"run_status":"NO_CASES","cases":{}}
        result={"run_status":"COMPLETED","cases":cases}
        if target and (not (p/"focal_hit.txt").exists() or (p/"focal_hit.txt").read_text()!="1"):
            result["run_status"]="TARGET_NOT_EXERCISED"
        if cov and (p/"coverage.json").exists():
            c=json.loads((p/"coverage.json").read_text())["totals"]
            result["statement_coverage"]=100*c["covered_lines"]/c["num_statements"] if c["num_statements"] else None
            result["branch_coverage"]=100*c["covered_branches"]/c["num_branches"] if c.get("num_branches") else 0.0
        return result

def evaluate_task(k,test,ref,mutants,engine,timeout,jobs=1,coverage=False,prefilter_reference=False,target=""):
    reference=run_suite(ref,test,engine,timeout,coverage,target)
    rc=reference["cases"];rstat={i:v["status"] for i,v in rc.items()}
    ref_pass=reference["run_status"]=="COMPLETED" and bool(rc) and all(v=="PASS" for v in rstat.values())
    # Only ranking uses this prefilter; final evaluation still needs paired outcomes for FAR.
    if prefilter_reference and not ref_pass:mutants=[]
    mrows=[];case_rows=[];false=set();failing=set();paired_false=paired_fail=0
    for label,case in rc.items():
        case_rows.append(dict(Dataset_ID=k,variant="reference",test_case=label,**case))
    def execute(m):
        return run_suite(m["code"],test,engine,timeout,target=target)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for m,out in zip(mutants,pool.map(execute,mutants)):
            cases=out["cases"];status=out["run_status"]
            matched=set(cases)==set(rc) and bool(rc)
            determinate=status=="COMPLETED" and matched and all(c["status"] in ("PASS","FAIL") for c in cases.values())
            for label,c in cases.items():
                case_rows.append(dict(Dataset_ID=k,variant=m["mutant_id"],test_case=label,**c))
                if matched and label in rstat and rstat[label] in ("PASS","FAIL") and c["status"]=="FAIL":
                    failing.add(label);paired_fail+=1
                    if rstat[label]=="FAIL":false.add(label);paired_false+=1
            outcome="NOT_MS_ELIGIBLE"
            if ref_pass:
                if determinate: outcome="KILLED" if any(c["status"]=="FAIL" for c in cases.values()) else "SURVIVED"
                else: outcome="INCONCLUSIVE"
            mrows.append(dict(Dataset_ID=k,mutant_id=m["mutant_id"],operator=m.get("operator",""),
                              mutant_sha256=m["mutant_sha256"],run_status=status,
                              outcome=outcome,case_set_matches_reference=matched,determinate=determinate,
                              failed_cases=sum(c["status"]=="FAIL" for c in cases.values()),
                              error_cases=sum(c["status"]=="ERROR" for c in cases.values()),
                              detail=out.get("detail","")))
    mc=Counter(x["outcome"] for x in mrows)
    refc=Counter(rstat.values())
    attempted=len(mutants)
    killed=mc["KILLED"];survived=mc["SURVIVED"];inc=mc["INCONCLUSIVE"]
    resolved=killed+survived
    return dict(Dataset_ID=k,reference_run_status=reference["run_status"],reference_detail=reference.get("detail",""),
                reference_suite_pass=ref_pass,reference_pass=refc["PASS"],reference_fail=refc["FAIL"],
                reference_error=refc["ERROR"],reference_skip=refc["SKIP"],reference_cases=len(rc),
                attempted_mutants=attempted,killed=killed,survived=survived,
                inconclusive_MS_eligible=inc,not_MS_eligible=mc["NOT_MS_ELIGIBLE"],
                determinate_case_runs=sum(x["determinate"] for x in mrows),
                timeout_runs=sum(x["run_status"]=="TIMEOUT" for x in mrows),
                harness_error_runs=sum(x["run_status"] in ("HARNESS_ERROR","NO_CASES","SYNTAX_ERROR") for x in mrows),
                MS=100*killed/attempted if ref_pass and attempted else None,
                MS_resolved=100*killed/resolved if ref_pass and resolved else None,
                MS_upper=100*(killed+inc)/attempted if ref_pass and attempted else None,
                T_fail=len(failing),T_false=len(false),FAR=100*len(false)/len(failing) if failing else None,
                paired_failing_events=paired_fail,paired_false_alarm_events=paired_false,
                statement_coverage=reference.get("statement_coverage"),branch_coverage=reference.get("branch_coverage"),
                test_sha256=sha(test)),mrows,case_rows

def summarize(rows):
    s={"tasks":len(rows),"evaluated_tasks":sum(r.get("reference_run_status") not in ("DISCARDED","MISSING_TEST") for r in rows)}
    for name in ("reference_cases","reference_pass","reference_fail","reference_error","reference_skip","attempted_mutants","killed","survived","inconclusive_MS_eligible","not_MS_eligible","timeout_runs","harness_error_runs","T_fail","T_false","paired_failing_events","paired_false_alarm_events"):
        s[name]=sum(r.get(name,0) for r in rows)
    s["reference_passing_suites"]=sum(bool(r.get("reference_suite_pass")) for r in rows)
    for metric in ("MS","MS_resolved","FAR","statement_coverage","branch_coverage"):
        defined=[r[metric] for r in rows if r.get(metric) is not None]
        s[metric+"_macro_pct"]=mean(defined) if defined else None
        s[metric+"_defined_tasks"]=len(defined)
        s[metric+"_undefined_tasks"]=len(rows)-len(defined)
    s["MS_eligible_attempted_mutants"]=s["killed"]+s["survived"]+s["inconclusive_MS_eligible"]
    s["MS_pooled_attempted_pct"]=100*s["killed"]/s["MS_eligible_attempted_mutants"] if s["MS_eligible_attempted_mutants"] else None
    s["MS_pooled_resolved_pct"]=100*s["killed"]/(s["killed"]+s["survived"]) if s["killed"]+s["survived"] else None
    s["FAR_pooled_unique_test_pct"]=100*s["T_false"]/s["T_fail"] if s["T_fail"] else None
    return s

def evaluate(tests,refs,mutants,out,engine="pytest",timeout=5,jobs=1,coverage=False,task_ids=None):
    if engine=="pytest":
        import importlib.util
        if importlib.util.find_spec("pytest") is None or (coverage and importlib.util.find_spec("coverage") is None):
            raise ValueError("Install evaluation dependencies: python -m pip install pytest sortedcontainers")
    if timeout<=0 or jobs<1:raise ValueError("timeout and jobs must be positive")
    rows=[];mrows=[];cases=[]
    lookup=index(tests)
    ids=task_ids or list(lookup)
    missing=[k for k in ids if k not in refs]
    if missing:raise ValueError("Missing reference IDs: "+", ".join(missing))
    for k in ids:
        row=lookup.get(k,{})
        test=test_text(row)
        discarded=str(row.get("Retained","")).lower() in ("false","0")
        if discarded or not test:
            rows.append(dict(Dataset_ID=k,reference_run_status="DISCARDED" if discarded else "MISSING_TEST",MS=None,FAR=None))
            continue
        r,m,c=evaluate_task(k,test,refs[k],mutants.get(k,[]),engine,timeout,jobs,coverage)
        rows.append(r);mrows.extend(m);cases.extend(c)
        print(f"{k}: ref {r['reference_pass']}/{r['reference_cases']}; MS={r['MS']}; FAR={r['FAR']}",flush=True)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    write(out/"per_task.csv",rows);write(out/"mutant_outcomes.csv",mrows);write(out/"test_case_outcomes.csv",cases)
    summary=summarize(rows)
    obj(out/"summary.json",summary)
    obj(out/"run_config.json",{"engine":engine,"python":sys.version,"timeout_seconds":timeout,"jobs":jobs,
                              "coverage":coverage,"task_ids":ids,
                              "reference_sha256":{k:sha(refs[k]) for k in ids},
                              "mutants":{k:[m["mutant_sha256"] for m in mutants.get(k,[])] for k in ids},
                              "equivalence_assessment":"NOT_ASSESSED","manual_equivalence_exclusions":0})
    return summary
