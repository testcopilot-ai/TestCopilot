"""Explicit task IDs, source separation and reproducible artifacts."""
import csv
import json
import hashlib
import re
from pathlib import Path
from .refinement import signature, BLOCKED

csv.field_size_limit(32 * 1024 * 1024)

def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def read(path):
    p = Path(path)
    if p.suffix.lower() == ".xlsx":
        import openpyxl
        book = openpyxl.load_workbook(p, read_only=True, data_only=True)
        try:
            rows = book.active.values
            headers = [str(h).strip() if h is not None else "" for h in next(rows)]
            if not all(headers) or len(headers)!=len(set(headers)):
                raise ValueError("Missing or duplicate spreadsheet headers")
            return [dict(zip(headers, x)) for x in rows if any(v is not None for v in x)]
        finally:
            book.close()
    with p.open(encoding="utf-8-sig", newline="") as f:
        if p.suffix.lower() == ".csv":
            return list(csv.DictReader(f))
        if p.suffix.lower() == ".jsonl":
            return [json.loads(x) for x in f if x.strip()]
        if p.suffix.lower() == ".json":
            obj = json.load(f)
            if not isinstance(obj, list):
                raise ValueError("JSON file must contain an array of records")
            return obj
        raise ValueError(f"Unsupported file format: {p.suffix}")

def write(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix == ".csv":
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with p.open("w", encoding="utf-8", newline="") as f:
            if keys:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list,dict)) else v for k,v in row.items()} for row in rows)
    else:
        with p.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row,ensure_ascii=False, allow_nan=False)+"\n")

def obj(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf-8")

def val(row, *keys):
    for k in keys:
        x = row.get(k)
        if isinstance(x,str) and x.strip():
            return x
        if k in row and isinstance(x,(int,float)):
            return str(x)
    return ""

def uid(row):
    return val(row,"Dataset_ID","Dataset_I","dataset_id","task_id","Task_ID","id").strip()

def index(rows):
    out = {}
    for row in rows:
        k = uid(row)
        if not k or k in out:
            raise ValueError(f"Missing or duplicate task ID: {k!r}")
        out[k] = row
    return out

def task_rows(path,limit=None,ids=None):
    """Project only requirements and signatures; never carry reference columns."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    out = []
    for key,row in index(read(path)).items():
        if ids is not None and key not in ids:
            continue
        r=val(row,"Functional_Requirement","Functional Requirement","Requirement","requirement","Functional","r","Function")
        m=val(row,"Method_Signature","Method Signature","Function_Signature","Signature","signature","m")
        r=re.sub(r"(?i)^functional[ _]requirement\s*:\s*","",r,count=1)
        r=re.split(r"(?im)^\s*(?:Test Case|Additional Functions|Instructions)\s*:",r,1)[0]
        parts=re.split(r"(?im)^\s*(?:Method[ _])?Signature\s*:\s*",r,1)
        if len(parts)==2:
            r,m=parts[0],m or parts[1]
        embedded=re.findall(r"(?m)^[ \t]*((?:async\s+)?def\s+\w+\s*\(.*\)[^\n]*)$",r)
        if len(embedded)==1 and (not m or embedded[0].strip().rstrip(":")==m.strip().rstrip(":")):
            m=m or embedded[0].strip()
            r=r.replace(embedded[0],"",1)
        if not r.strip() or not m.strip() or BLOCKED.search(r) or BLOCKED.search(m):
            raise ValueError(f"{key}: missing or prohibited requirement/signature content")
        signature(m)
        out.append({"Dataset_ID":key,"Functional_Requirement":r.strip(),"Method_Signature":m.strip()})
    if ids is not None and set(ids) != {uid(x) for x in out}:
        raise ValueError("Requested IDs missing from input.")
    if not out:
        raise ValueError("No tasks selected")
    return out[:limit]

def test_text(row):
    return val(row,"Fixed_Testcases","Generated_Testcases_Final","Testcases","test","Candidate_Test","Testcases_Original")

def reference_map(path):
    result={}
    for k,row in index(read(path)).items():
        code=val(row,"reference","Code","Reference_Code","code","source")
        if not code:
            raise ValueError(f"{k}: missing reference code")
        if row.get("reference_sha256") and row["reference_sha256"]!=sha(code):
            raise ValueError(f"{k}: reference hash mismatch")
        result[k]=code
    return result

def mutant_map(path, refs):
    groups={k:[] for k in refs}; seen=set(); hashes=set()
    for x in read(path):
        k=uid(x)
        if k not in refs:
            continue
        if x.get("generation_status","RETAINED").upper()!="RETAINED":
            continue
        if str(x.get("manually_excluded",0)).lower() not in ("0","false",""):
            raise ValueError("Manual equivalence exclusions are not supported")
        code=val(x,"code","mutant","source")
        if not code:
            raise ValueError(f"{k}: missing mutant code")
        mid=val(x,"mutant_id")
        h=sha(code)
        if not mid or mid in seen or (k,h) in hashes or h==sha(refs[k]):
            raise ValueError(f"Duplicate/unchanged mutant: {mid}")
        if x.get("mutant_sha256") and h!=x["mutant_sha256"]:
            raise ValueError(f"{mid}: mutant hash mismatch")
        if x.get("reference_sha256") and sha(refs[k])!=x["reference_sha256"]:
            raise ValueError(f"{mid}: reference hash mismatch")
        compile(code,"<mutant>","exec")
        seen.add(mid);hashes.add((k,h))
        groups[k].append(dict(x,Dataset_ID=k,code=code,mutant_id=mid,mutant_sha256=h))
    return groups
