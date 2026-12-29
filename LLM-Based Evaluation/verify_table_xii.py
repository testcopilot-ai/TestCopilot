#!/usr/bin/env python3
"""Offline Table XII statistical audit; does not call an LLM or execute generated code.

Requirements: Python 3, pandas, numpy, scipy, openpyxl.
Default: audit original server files. --layout uploaded selects the 12 uploaded copies.
Optional: --ms-input FILE --ms-scale fraction|percent
FILE must be a verified long-format table with dataset, configuration,
task_id, mutation_score (blank = undefined). Configuration C0-C3 or Temp 0-3.
Each row = one task/config. Use canonical task IDs and consistent held-out mutant
sets and eligibility rules. An optional mutant_set_hash column is checked
on paired rows. Do not pass LLM ratings, syntax status, or coverage as MS.
Alternatively, FILE can contain killed, executed, reference_pass and
optionally retained instead of mutation_score (unique eligible mutant counts).
Optional: --baseline-input FILE --baseline-scale fraction|percent
Use the same schema but replace configuration with method (TestCopilot,
Zero-Shot, Archcode, Pynguin, TESTEVAL, AutoCodeRover). The input must contain
genuine matched per-task scores, not the aggregate values from Table II.
Unverified historical scores cannot be inferred from validation logs.
"""
import argparse
import itertools
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

EXPECTED = {"HumanEval": 164, "MBPP": 151, "LeetCode": 210}
BASE = {
    "HumanEval": ["HumanEvalu_Tools_AI_Evaluation_Results.xlsx",
        "HumanEvalu_Tools_AI_Evaluation_Results_temp_1.xlsx",
        "HumanEvalu_Tools_AI_Evaluation_Results_temp_2.xlsx",
        "HumanEvalu_Tools_AI_Evaluation_Results_temp3.xlsx"],
    "MBPP": ["Mbpp_Tools_AI_Evaluation_Results.xlsx",
        "Mbpp_Tools_AI_Evaluation_Results_temp_1.xlsx",
        "Mbpp_Tools_AI_Evaluation_Results_temp_2.xlsx",
        "Mbpp_Tools_AI_Evaluation_Results_temp3.xlsx"],
    "LeetCode": ["Leetcode_agentai_temp_0_Temp_0.csv",
        "Leetcode_agentai_temp1_Temp_1.csv",
        "Leetcode_agentai_temp2_Temp_2.csv",
        "Leetcode_agentai_temp3_Temp_3.csv"]
}
UPLOAD_SUFFIX = {"HumanEval": [7,3,1,1], "MBPP":[8,2,1,1], "LeetCode":[7,1,1,1]}

def key(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())

def read(f):
    if f.suffix.lower() in {".xlsx", ".xls"}:
        d = pd.read_excel(f, dtype=str)
    else:
        d = pd.read_csv(f, dtype=str, encoding="utf-8-sig")
    d.columns = [key(c) for c in d.columns]
    if d.columns.duplicated().any():
        raise ValueError(f"Ambiguous normalized column names: {f}")
    return d

def holm(rows):
    """Holm step-down correction over all available p-values in this family."""
    ids = [i for i,r in enumerate(rows) if np.isfinite(r["p_raw"])]
    if not ids:
        return
    ids.sort(key=lambda i: rows[i]["p_raw"])
    running = 0.
    for j,i in enumerate(ids):
        running = max(running, (len(ids)-j)*rows[i]["p_raw"])
        rows[i]["p_holm"] = min(1.,running)

def save(rows, path, columns=None):
    d = pd.DataFrame(rows, columns=columns)
    d.to_csv(path,index=False,na_rep="")

def raw_audit(root, layout, out, notes):
    audit, statuses, reqs = [], {}, {}
    for ds,files in BASE.items():
        for c,name in enumerate(files):
            p = Path(name)
            if layout=="uploaded":
                p = p.with_name(p.stem+f"({UPLOAD_SUFFIX[ds][c]})"+p.suffix)
            p=root/p
            record={"dataset":ds,"configuration":f"C{c}","source":p.name,
                    "expected_tasks":EXPECTED[ds],"exists":p.is_file()}
            if not p.is_file():
                record["finding"]="missing input"
                audit.append(record)
                continue
            d=read(p)
            record["rows"]=len(d)
            record["has_numeric_ms_column"]=bool({"ms","mutationscore"} & set(d.columns))
            if "evaluation" in d:
                s=d["evaluation"].fillna("").str.strip()
                record["error_evaluation_rows"]=int(s.str.lower().str.startswith("error:").sum())
            if "functionalrequirement" in d:
                r=d["functionalrequirement"].dropna().str.strip()
                reqs[ds,c]=set(r[r.ne("")])
                record["unique_requirements"]=len(reqs[ds,c])
                if len(r)>len(reqs[ds,c]):
                    record["finding"]="duplicate requirement records; not assumed to be independent tasks"
            if "datasetid" in d and "status" in d:
                ids=d["datasetid"].astype("string").str.strip()
                st=d["status"].fillna("").str.strip().str.upper()
                record["unique_task_ids"]=ids.nunique()
                if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
                    record["finding"]="missing/duplicate task IDs; status pairing skipped"
                else:
                    valid=st.isin(["PASS","FAIL","INVALID_SYNTAX"])
                    if not valid.all():
                        record["unknown_status_rows"]=int((~valid).sum())
                    statuses[ds,c]=pd.Series(np.where(valid,st.eq("PASS").astype(float),np.nan),index=ids)
                    record.update(pass_count=int(st.eq("PASS").sum()),
                        fail_count=int(st.eq("FAIL").sum()),
                        invalid_syntax_count=int(st.eq("INVALID_SYNTAX").sum()))
            audit.append(record)
    for r in audit:
        ds,c=r["dataset"],int(r["configuration"][1:])
        a=reqs.get((ds,c))
        others=[(other,other_c,reqs[other,other_c])
            for other in ("HumanEval","MBPP") if other!=ds
            for other_c in range(4) if (other,other_c) in reqs]
        if a and ds in ("HumanEval","MBPP"):
            matches=[f"{other} C{other_c}" for other,other_c,b in others
                     if a==b and len(a)==EXPECTED[other]]
            if matches:
                r["finding"]="WRONG DATASET mapping: exact complete requirement set of "+", ".join(matches)
                notes.append(f"{ds} C{c}: {r['finding']}")
    save(audit,out/"raw_input_audit.csv")
    summ, pair = [], []
    for (ds,c),s in statuses.items():
        vals=s.dropna()
        summ.append({"dataset":ds,"configuration":f"C{c}","assigned_tasks":EXPECTED[ds],
            "defined_status_tasks":len(vals),"pass_count":int(vals.sum()),"pass_pct":100*vals.mean()})
    for ds in EXPECTED:
        for a,b in itertools.combinations(range(4),2):
            if (ds,a) not in statuses or (ds,b) not in statuses: continue
            p=pd.concat([statuses[ds,a],statuses[ds,b]],axis=1,join="inner").dropna()
            if p.empty: continue
            x,y=p.iloc[:,0],p.iloc[:,1]
            b1=int(((x==1)&(y==0)).sum()); b2=int(((x==0)&(y==1)).sum())
            pv=binomtest(b1,b1+b2,.5).pvalue if b1+b2 else 1.
            pair.append({"dataset":ds,"comparison":f"C{a} vs C{b}","metric":"syntax_validation_status_only",
                "n_paired":len(p),"first_only_pass":b1,"second_only_pass":b2,
                "test":"exact McNemar","p_raw":pv})
    holm(pair)
    save(summ,out/"syntax_validation_summary.csv",["dataset","configuration","assigned_tasks","defined_status_tasks","pass_count","pass_pct"])
    save(pair,out/"syntax_validation_pairwise.csv",["dataset","comparison","metric","n_paired","first_only_pass","second_only_pass","test","p_raw","p_holm"])
    notes.append(f"Raw file audit: {sum(bool(r['exists']) for r in audit)}/12 files present.")
    notes.append("Syntax-validation summaries and McNemar results are NOT mutation scores.")
    return audit

def choose(d,names,required=True):
    hits=[n for n in names if n in d]
    if len(hits)>1: raise ValueError(f"Ambiguous columns {hits}. Use one canonical column.")
    if not hits:
        if required: raise ValueError(f"Missing one of columns {names}")
        return None
    return hits[0]

def numeric(s):
    a=s.astype("string").str.strip()
    n=pd.to_numeric(a.where(~a.str.lower().isin(["","n/a","na","nan","undefined"])),errors="coerce")
    invalid=a.notna() & ~a.str.lower().isin(["","n/a","na","nan","undefined"]) & n.isna()
    if invalid.any(): raise ValueError("Invalid numeric text; do not substitute zero for undefined values.")
    return n.astype(float)

def boolean(s):
    a=s.astype("string").str.strip().str.lower()
    mapping={"true":True,"1":True,"pass":True,"yes":True,"false":False,"0":False,"fail":False,"no":False}
    v=a.map(mapping)
    if v.isna().any(): raise ValueError("Invalid or missing eligibility flag")
    return v.astype(bool)

METHODS=["TestCopilot","Zero-Shot","Archcode","Pynguin","TESTEVAL","AutoCodeRover"]

def canonical_ms(f, scale, baseline=False):
    raw=read(f)
    ds=choose(raw,["dataset","benchmark"])
    conf=choose(raw,["method","approach","baseline"]) if baseline else choose(raw,["configuration","config","temperature","temp"])
    task=choose(raw,["taskid","datasetid","problemid"])
    m=choose(raw,["mutationscore","ms","mspercent"],False)
    d=pd.DataFrame(index=raw.index)
    d["dataset"]=raw[ds].str.strip().str.lower().map({k.lower():k for k in EXPECTED})
    if baseline:
        d["configuration"]=raw[conf].map(key).map({key(v):v for v in METHODS})
    else:
        d["configuration"]=raw[conf].str.strip().str.lower().str.extract(r"^(?:c|temp[ _-]?|temperature[ _-]?)?([0-3])$",expand=False).map(lambda v: f"C{v}" if pd.notna(v) else None)
    d["task_id"]=raw[task].str.strip()
    if d[["dataset","configuration","task_id"]].isna().any().any() or d["task_id"].eq("").any():
        raise ValueError("Invalid dataset, configuration/method or task ID. Use recognized labels and canonical task IDs.")
    if d.duplicated(["dataset","configuration","task_id"]).any():
        raise ValueError("Duplicate task/config rows; reconcile genuine repeated measurements first.")
    rf=choose(raw,["referencepass","referencepassing"],False)
    retained=choose(raw,["retained"],False)
    if m:
        if not scale: raise ValueError("--ms-scale fraction or percent is required for precomputed scores.")
        d["ms"]=numeric(raw[m])/(100 if scale=="percent" else 1)
        if rf and d.loc[~boolean(raw[rf]),"ms"].notna().any():
            raise ValueError("Defined MS for a reference-ineligible task.")
        if retained and d.loc[~boolean(raw[retained]),"ms"].notna().any():
            raise ValueError("Defined MS for a discarded task.")
    else:
        k=numeric(raw[choose(raw,["killed","killedmutants","mkilled"])])
        e=numeric(raw[choose(raw,["executed","executedmutants","mexecuted"])])
        if not rf: raise ValueError("reference_pass is required when computing MS from counts.")
        if ((k<0)|(e<0)|(k>e)|((k%1)!=0)&k.notna()|((e%1)!=0)&e.notna()).any():
            raise ValueError("Invalid mutant counts.")
        ok=boolean(raw[rf]) & (e>0)
        if retained: ok &= boolean(raw[retained])
        d["ms"]=(k/e).where(ok)
    if ((d.ms<0)|(d.ms>1)|np.isinf(d.ms)).any():
        raise ValueError("Mutation Score outside [0,1]; check scale.")
    if "mutantsethash" in raw:
        d["mutant_set_hash"]=raw["mutantsethash"].str.strip()
    for (ds,c),g in d.groupby(["dataset","configuration"]):
        if len(g)>EXPECTED[ds]: raise ValueError(f"{ds} {c} exceeds expected cohort.")
    return d

def a12(x,y):
    """Vargha-Delaney A12: P(X>Y)+0.5P(X=Y), all cross-sample pairs."""
    y=np.sort(y)
    lo=np.searchsorted(y,x,side="left")
    hi=np.searchsorted(y,x,side="right")
    return float((lo+hi).sum()/(2*len(x)*len(y)))

def ms_statistics(d,out,notes):
    summary, rows, aggregate = [], [], []
    for ds,g in d.groupby("dataset",sort=False):
        means=[]; all_ids={}
        for c in ["C0","C1","C2","C3"]:
            h=g[g.configuration==c]; n=len(h); v=h.ms.dropna()
            all_ids[c]=set(h.task_id)
            mean=float(v.mean()) if len(v) else np.nan
            means.append(mean)
            summary.append({"dataset":ds,"configuration":c,"expected_tasks":EXPECTED[ds],
                "recorded_tasks":n,"defined_ms_tasks":len(v),"undefined_or_missing":EXPECTED[ds]-len(v),
                "mean_ms_fraction":mean,"sample_sd_ms_fraction":v.std(ddof=1)})
        pooled=g.ms.dropna()
        aggregate.append({"dataset":ds,"unweighted_mean_of_four_config_means":float(np.mean(means))
                          if all(np.isfinite(means)) else np.nan,
                          "defined_task_config_observations":len(pooled),
                          "pooled_descriptive_mean":pooled.mean() if len(pooled) else np.nan,
                          "pooled_descriptive_sample_sd":pooled.std(ddof=1)})
        if len({frozenset(v) for v in all_ids.values()})!=1:
            notes.append(f"{ds}: configuration task rosters differ; paired comparison uses common defined IDs only.")
        for a,b in itertools.combinations(["C0","C1","C2","C3"],2):
            u=g[g.configuration==a].set_index("task_id")
            v=g[g.configuration==b].set_index("task_id")
            pair=u[["ms"]].join(v[["ms"]],how="inner",lsuffix="_a",rsuffix="_b").dropna()
            if "mutant_set_hash" in d:
                ha=u.loc[pair.index,"mutant_set_hash"]
                hb=v.loc[pair.index,"mutant_set_hash"]
                if ha.isna().any() or hb.isna().any() or not (ha==hb).all():
                    raise ValueError(f"{ds} {a}/{b}: missing or differing evaluation mutant hashes.")
            elif not pair.empty:
                notes.append(f"{ds} {a}/{b}: mutant-set equality not independently checked (no hashes supplied).")
            x=pair.ms_a.to_numpy();y=pair.ms_b.to_numpy()
            if len(x)<2:
                pv=effect=np.nan; outcome="insufficient_common_defined_tasks"
            else:
                diff=np.round(x-y,12)
                if np.all(diff==0): pv=1.; outcome="all_paired_values_equal"
                else: pv=float(wilcoxon(diff,alternative="two-sided",zero_method="wilcox").pvalue); outcome="tested"
                effect=a12(x,y)
            rows.append({"dataset":ds,"comparison":f"{a} vs {b}","n_paired":len(x),
                "first_mean":x.mean() if len(x) else np.nan,
                "second_mean":y.mean() if len(y) else np.nan,
                "mean_difference":(x-y).mean() if len(x) else np.nan,
                "test":"Wilcoxon signed-rank","p_raw":pv,"Vargha_Delaney_A12":effect,
                "outcome":outcome})
    holm(rows)
    save(summary,out/"mutation_score_summary.csv")
    save(aggregate,out/"mutation_score_aggregate.csv")
    save(rows,out/"mutation_score_pairwise.csv")
    d.to_csv(out/"input_per_task_ms.csv",index=False,na_rep="")
    notes.append("Holm correction applied across all available MS tests in one family; all-six comparisons attempted per dataset.")
    notes.append("Scores/SD expressed as fractions; A12=0.5 corresponds to no marginal dominance. Zero estimated difference does not establish equivalence. Aggregate pooled SD is descriptive over task/config observations, not an independent-sample uncertainty estimate.")

def baseline_statistics(d,out,notes):
    rows=[]
    for ds,g in d.groupby("dataset",sort=False):
        for b in METHODS[1:]:
            u=g[g.configuration=="TestCopilot"].set_index("task_id")
            v=g[g.configuration==b].set_index("task_id")
            pair=u[["ms"]].join(v[["ms"]],how="inner",lsuffix="_a",rsuffix="_b").dropna()
            if "mutant_set_hash" in d:
                ha=u.loc[pair.index,"mutant_set_hash"]
                hb=v.loc[pair.index,"mutant_set_hash"]
                if ha.isna().any() or hb.isna().any() or not (ha==hb).all():
                    raise ValueError(f"{ds}: TestCopilot vs {b}: missing or differing evaluation mutant hashes.")
            elif not pair.empty:
                notes.append(f"{ds}: TestCopilot vs {b}: mutant-set equality not independently checked.")
            x=pair.ms_a.to_numpy(); y=pair.ms_b.to_numpy()
            diff=np.round(x-y,12)
            if len(x)<2:
                pv=effect=np.nan; outcome="insufficient_common_defined_tasks"
            else:
                pv=1. if np.all(diff==0) else float(wilcoxon(diff,alternative="two-sided",zero_method="wilcox").pvalue)
                effect=a12(x,y); outcome="all_paired_values_equal" if np.all(diff==0) else "tested"
            rows.append({"dataset":ds,"comparison":f"TestCopilot vs {b}",
                "n_paired":len(x),"first_defined_tasks":u.ms.notna().sum(),
                "second_defined_tasks":v.ms.notna().sum(),
                "first_mean":x.mean() if len(x) else np.nan,"second_mean":y.mean() if len(y) else np.nan,
                "mean_difference":(x-y).mean() if len(x) else np.nan,
                "test":"Wilcoxon signed-rank","p_raw":pv,"Vargha_Delaney_A12":effect,"outcome":outcome})
    holm(rows)
    save(rows,out/"baseline_pairwise.csv")
    d.rename(columns={"configuration":"method"}).to_csv(out/"input_baseline_per_task_ms.csv",index=False,na_rep="")
    notes.append("Baseline comparisons use a separate Holm family across available TestCopilot-vs-baseline tests.")


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir",type=Path,default=Path("."))
    ap.add_argument("--layout",choices=["server","uploaded"],default="server")
    ap.add_argument("--ms-input",type=Path,help="Optional verified long-format per-task mutation results file")
    ap.add_argument("--ms-scale",choices=["fraction","percent"],help="Scale for explicit MS column")
    ap.add_argument("--baseline-input",type=Path,help="Optional matched per-task MS results by method")
    ap.add_argument("--baseline-scale",choices=["fraction","percent"])
    ap.add_argument("--out",type=Path,default=Path("table_xii_verified"))
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    notes=[]
    try:
        raw_audit(args.raw_dir,args.layout,args.out,notes)
        if args.ms_input:
            d=canonical_ms(args.ms_input,args.ms_scale)
            ms_statistics(d,args.out,notes)
        else:
            notes.append("TABLE XII MS NOT RECOMPUTED: no verified per-task MS/count file was supplied.")
            notes.append("Recover genuine per-task mutation results by configuration and canonical task IDs; do not infer MS from LLM evaluation or syntax PASS.")
        if args.baseline_input:
            b=canonical_ms(args.baseline_input,args.baseline_scale,baseline=True)
            baseline_statistics(b,args.out,notes)
        else:
            notes.append("BASELINE MS TESTS NOT RECOMPUTED: no matched per-task baseline MS data supplied.")
        rc=0
    except Exception as e:
        notes.append("STOPPED: "+str(e))
        rc=2
    (args.out/"audit_report.txt").write_text("\n".join(dict.fromkeys(notes))+"\n")
    print("\n".join(dict.fromkeys(notes)))
    print(f"Outputs: {args.out.resolve()}")
    return rc

if __name__=="__main__":
    sys.exit(main())
