#!/usr/bin/env python3
"""Build/resume the TestCopilot SWE-bench 50 replication package.

Performance fixes: no recursive scan of the whole workspace; task directories
are indexed once from known roots; validation is copied only from validation_50
and validation_46_repaired. Original experiment files are never modified.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, re, shutil
from pathlib import Path
from typing import Any

TASK_LIST = "swebench_balanced_50_LOCAL.csv"
INPUT_ROOTS = ["real_project_tasks_50", "real_project_tasks_50_complete", "real_project_tasks_50_repaired"]
GENERATION_ROOTS = ["outputs_50", "outputs_50_repair", "outputs_50_repaired", "outputs_50_rerun",
                    "run_logs_50", "run_logs_50_repair", "run_logs_50_repaired", "run_logs_50_rerun"]
VALIDATION_ROOTS = ["validation_50", "validation_46_repaired"]
EXCLUDED = {".git", ".venv", "venv", "envs", "site-packages", "__pycache__", "node_modules", ".conda", "conda"}
TEXT_SUFFIXES = {".txt", ".md", ".log", ".py", ".sh", ".bash", ".csv", ".json", ".yaml", ".yml", ".xml", ".patch", ".diff", ".toml", ".ini"}
COPY_SUFFIXES = TEXT_SUFFIXES | {".xlsx", ".pdf"}
TOKENS = ("swebench", "real_project", "real-project", "task_selection", "selection", "validation", "validate", "autocoderover", "run_50", "run50", "acr")
ABS_PATH = re.compile(r"(?<![A-Za-z0-9])/(?:home|mnt|tmp|Users)/[^\s\"'<>;,\)\]]+")
SECRET_PATTERNS = [
    re.compile(r"(?i)(api[_-]?key\s*[:=]\s*)['\"]?[^'\"\s,]{12,}"),
    re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[A-Za-z0-9._\-]+"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
]


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists(): return []
    with path.open(encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))

def id_column(rows):
    if not rows: return None
    for wanted in ("instance_id", "task_id", "instance", "id"):
        for key in rows[0]:
            if key and key.strip().lower() == wanted: return key
    for key in rows[0]:
        if key and ("instance" in key.lower() or "task_id" in key.lower()): return key
    return None

def ids_csv(path):
    rows=read_rows(path); col=id_column(rows)
    return {str(r.get(col, "")).strip() for r in rows if col and str(r.get(col, "")).strip()}

def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None: fields=list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        if not fields: f.write(""); return
        w=csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def redact_text(s):
    s=ABS_PATH.sub("[LOCAL_PATH_OMITTED]", s)
    for p in SECRET_PATTERNS: s=p.sub(lambda m: (m.group(1)+"[REDACTED]") if m.lastindex else "[REDACTED]", s)
    return s

def redact_json(x):
    if isinstance(x, dict):
        out={}
        for k,v in x.items():
            if re.search(r"(api.?key|access.?token|refresh.?token|password|secret|credential)", str(k), re.I): out[k]="[REDACTED]"
            elif re.search(r"(path|source_csv|workspace|checkout|local_dir|output_dir)", str(k), re.I): out[k]="[LOCAL_PATH_OMITTED]" if v else v
            else: out[k]=redact_json(v)
        return out
    if isinstance(x, list): return [redact_json(v) for v in x]
    if isinstance(x, str): return redact_text(x)
    return x

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""): h.update(chunk)
    return h.hexdigest()

class Builder:
    def __init__(self, workspace: Path, source: Path, output: Path):
        self.workspace=workspace.resolve(); self.source=source.resolve(); self.output=output.resolve()
        self.tasks=[]; self.original_ids=[]; self.repaired_ids=set(); self.complete_ids=set(); self.all_ids=[]
        self.index={}; self.artifacts={}; self.skipped=[]; self.task_manifest=[]

    def load(self):
        p=self.source/"task_selection"/TASK_LIST
        rows=read_rows(p); col=id_column(rows)
        if not col: raise FileNotFoundError(f"Missing/invalid original cohort CSV: {p}")
        seen=set()
        for r in rows:
            tid=str(r.get(col, "")).strip()
            if tid and tid not in seen: self.tasks.append({**r,"instance_id":tid}); seen.add(tid)
            elif tid: raise ValueError(f"Duplicate task ID: {tid}")
        if len(self.tasks)!=50: raise ValueError(f"Expected 50 LOCAL tasks, found {len(self.tasks)}")
        self.original_ids=[r["instance_id"] for r in self.tasks]
        self.repaired_ids=ids_csv(self.source/"task_selection"/"validation_results_46_repaired.csv")
        complete=self.source/"task_selection"/"swebench_balanced_50_COMPLETE.csv"
        if not complete.exists(): complete=self.source/"SWEbench_50_replication"/"selection"/"swebench_balanced_50_COMPLETE.csv"
        self.complete_ids=ids_csv(complete)
        self.complete_source = "CSV" if self.complete_ids else ""
        if not self.complete_ids:
            # The supplied archive has the 50 COMPLETE task-input directories,
            # but its COMPLETE CSV is absent. Use their exact directory IDs and
            # report this fallback explicitly rather than inventing a CSV.
            root = self.source / "real_project_tasks_50_complete"
            if root.is_dir():
                for d in root.iterdir():
                    if d.is_dir() and not d.is_symlink():
                        name = d.name
                        tid = re.sub(r"^\d+_", "", name)
                        self.complete_ids.add(tid)
                self.complete_source = "directory names (COMPLETE CSV absent)"
        self.all_ids=self.original_ids+sorted((self.repaired_ids-set(self.original_ids)))

    def index_roots(self):
        """One shallow pass per known root; no workspace.rglob()."""
        for root_name in INPUT_ROOTS+GENERATION_ROOTS+VALIDATION_ROOTS:
            root=self.source/root_name; m={tid:[] for tid in self.all_ids}
            if root.is_dir():
                for d in root.iterdir():
                    if not d.is_dir() or d.is_symlink(): continue
                    for tid in self.all_ids:
                        if d.name==tid or d.name.endswith("_"+tid) or d.name.endswith(tid): m[tid].append(d)
            for tid in m: m[tid].sort(key=lambda p:p.name)
            self.index[root_name]=m

    def matches(self, root_name, tid): return self.index.get(root_name,{}).get(tid,[])

    def _payload(self, src):
        try:
            if src.suffix.lower()==".json":
                return (json.dumps(redact_json(json.loads(src.read_text(encoding="utf-8"))),indent=2,ensure_ascii=False)+"\n").encode()
            if src.suffix.lower() in TEXT_SUFFIXES: return redact_text(src.read_text(encoding="utf-8",errors="replace")).encode()
            return src.read_bytes()
        except Exception as e:
            self.skipped.append({"source":str(src),"reason":f"read error: {type(e).__name__}: {e}"}); return None

    def copy_file(self, src, dst, category):
        if not src.is_file() or src.is_symlink(): return False
        if any(x.lower() in EXCLUDED for x in src.parts):
            self.skipped.append({"source":str(src),"reason":"excluded directory"}); return False
        if re.search(r"(^|/)(\.env($|\.)|id_rsa|id_ed25519|credentials?(\.|$)|secrets?(\.|$))",src.as_posix(),re.I):
            self.skipped.append({"source":str(src),"reason":"sensitive filename"}); return False
        if src.stat().st_size>90*1024*1024:
            self.skipped.append({"source":str(src),"reason":"over 90 MiB; review for Git LFS"}); return False
        if src.resolve()==dst.resolve(): return True
        data=self._payload(src)
        if data is None: return False
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not (dst.exists() and dst.is_file() and dst.read_bytes()==data):
            tmp=dst.with_name(dst.name+".tmp"); tmp.write_bytes(data); tmp.replace(dst)
        rel=dst.relative_to(self.output).as_posix()
        try: src_rel=src.relative_to(self.workspace).as_posix()
        except ValueError: src_rel=src.name
        self.artifacts[rel]={"category":category,"source_path":src_rel,"package_path":rel,"size_bytes":dst.stat().st_size,"sha256":sha256(dst)}
        return True

    def copy_tree(self, src_dir, dst_dir, category):
        n=0
        if not src_dir.is_dir() or src_dir.is_symlink(): return n
        for p in sorted(src_dir.rglob("*")):
            if p.is_symlink() or not p.is_file(): continue
            if any(x.lower() in EXCLUDED for x in p.relative_to(src_dir).parts): continue
            if self.copy_file(p,dst_dir/p.relative_to(src_dir),category): n+=1
        return n

    def copy_task_root(self, tid, task_dir, root_name, dest_base, category):
        root=self.source/root_name; n=0
        for d in self.matches(root_name,tid):
            rel=d.relative_to(root)
            n+=self.copy_tree(d,dest_base/root_name/rel,category)
        return n

    def copy_shared(self):
        sel=self.source/"task_selection"
        if sel.is_dir():
            for p in sorted(sel.iterdir()):
                if p.is_file() and p.suffix.lower() in COPY_SUFFIXES: self.copy_file(p,self.output/"selection"/p.name,"selection")
        complete_candidates=[self.source/"task_selection"/"swebench_balanced_50_COMPLETE.csv",self.source/"SWEbench_50_replication"/"selection"/"swebench_balanced_50_COMPLETE.csv"]
        for p in complete_candidates:
            if p.exists(): self.copy_file(p,self.output/"selection"/"swebench_balanced_50_COMPLETE.csv","cohort_variant_selection"); break
        audit=self.source/"artifact_audit_50.csv"
        if audit.exists(): self.copy_file(audit,self.output/"audit"/audit.name,"audit")
        final=self.source/"final_best_results"
        if final.is_dir():
            for p in final.iterdir():
                if p.is_file(): self.copy_file(p,self.output/"final_best_results"/p.name,"final_best_result")
        shims=self.source/"validation_shims"
        if shims.is_dir():
            for p in shims.iterdir():
                if p.is_file() and p.suffix.lower() in {".py",".txt",".md"}: self.copy_file(p,self.output/"validation_shims"/p.name,"validation_shim")

    def copy_scripts(self):
        # Top-level scripts only; deliberately no recursive workspace scan.
        for p in self.workspace.iterdir():
            if p.is_file() and p.suffix.lower() in {".py",".sh",".bash"} and (p.name==Path(__file__).name or p.name=="audit_50_artifacts.py" or any(t in p.name.lower() for t in TOKENS)):
                if p.name!=Path(__file__).name: self.copy_file(p,self.output/"scripts"/"workspace"/p.name,"candidate_script_not_yet_verified")
        # Small bounded set already collected by the previous builder.
        old=self.source/"SWEbench_50_replication"/"scripts"/"candidates"
        if old.is_dir():
            for p in old.rglob("*"):
                if p.is_file() and p.suffix.lower() in {".py",".sh",".bash"} and p.name!="build_swebench50_package.py":
                    self.copy_file(p,self.output/"scripts"/"candidates"/p.relative_to(old),"candidate_script_not_yet_verified")
        self.copy_file(Path(__file__).resolve(),self.output/"scripts"/Path(__file__).name,"package_builder")

    def build_one_task(self, i, tid, original=True):
        task_dir=(self.output/"tasks"/f"{i:03d}_{tid}") if original else (self.output/"tasks"/"repaired_variant_replacements"/tid)
        task_dir.mkdir(parents=True,exist_ok=True)
        in_counts={}
        for root_name in INPUT_ROOTS:
            n=0
            for d in self.matches(root_name,tid):
                if root_name=="real_project_tasks_50" and original: dest=task_dir/"input"/d.name
                else: dest=task_dir/"input_variants"/root_name/d.name
                n+=self.copy_tree(d,dest,"task_input")
            in_counts[root_name]=n
        gen_counts={}
        for root_name in GENERATION_ROOTS:
            gen_counts[root_name]=self.copy_task_root(tid,task_dir,root_name,task_dir/"generation","generation_or_log")
        val_counts={}
        for root_name in VALIDATION_ROOTS:
            n=0; root=self.source/root_name
            for d in self.matches(root_name,tid):
                rel=d.relative_to(self.workspace)
                n+=self.copy_tree(d,task_dir/"validation"/"discovered"/rel,"validation_artifact")
            val_counts[root_name]=n

        def generated(rn): return any((d/"generated_test.py").is_file() for d in self.matches(rn,tid))
        meta={}
        meta_roots=["real_project_tasks_50"] if original else ["real_project_tasks_50_repaired"]
        for rn in meta_roots:
            for d in self.matches(rn,tid):
                mp=d/"metadata.json"
                if mp.exists():
                    try: meta=json.loads(mp.read_text(encoding="utf-8"))
                    except Exception: meta={}
                    break
        self.task_manifest.append({
            "instance_id":tid,"cohort_role":"original_LOCAL_50" if original else "repaired_variant_replacement",
            "original_LOCAL_50_member":tid in set(self.original_ids),"repaired_validation_member":tid in self.repaired_ids,
            "complete_candidate_member":tid in self.complete_ids,"metadata_status":meta.get("status",""),
            "base_commit_present":bool(meta.get("base_commit")),"repo_path_string_present":bool(meta.get("repo_path")),
            "original_input_found":bool(self.matches("real_project_tasks_50",tid)),
            "complete_input_found":bool(self.matches("real_project_tasks_50_complete",tid)),
            "repaired_input_found":bool(self.matches("real_project_tasks_50_repaired",tid)),
            "original_generated_test":generated("outputs_50"),"repair_intermediate_generated_test":generated("outputs_50_repair"),
            "repaired_generated_test":generated("outputs_50_repaired"),"rerun_generated_test":generated("outputs_50_rerun"),
            "original_validation_dir":bool(self.matches("validation_50",tid)),"repaired_validation_dir":bool(self.matches("validation_46_repaired",tid)),
            "input_files_copied":sum(in_counts.values()),"generation_files_copied":sum(gen_counts.values()),"validation_files_copied":sum(val_counts.values())})

    def validation_stats(self, filename):
        rows=read_rows(self.source/"task_selection"/filename)
        if not rows:return {"rows":0,"unique":0,"generated_tests":0,"valid":0,"not_run":0,"notes":{}}
        notes={}
        for r in rows:
            k=r.get("notes","") or "(blank)"; notes[k]=notes.get(k,0)+1
        return {"rows":len(rows),"unique":len({r.get("instance_id","") for r in rows}),
                "generated_tests":sum(int(float(r.get("generated_tests") or 0)) for r in rows),
                "valid":sum(str(r.get("valid_regression","")).lower()=="true" for r in rows),
                "not_run":sum(str(r.get("buggy_status","")).upper()=="NOT_RUN" for r in rows),"notes":notes}

    def write_reports(self):
        local=self.original_ids; repaired=self.repaired_ids; complete=self.complete_ids
        cohort_rows=[]
        all_ids=sorted(set(local)|repaired|complete)
        for tid in all_ids: cohort_rows.append({"instance_id":tid,"LOCAL_50":tid in local,"COMPLETE_candidate_50":tid in complete,"original_validation_50":tid in ids_csv(self.source/"task_selection"/"validation_results_50.csv"),"repaired_variant_validation":tid in repaired})
        write_csv(self.output/"manifests"/"cohort_reconciliation.csv",cohort_rows)
        write_csv(self.output/"manifests"/"task_manifest.csv",self.task_manifest)
        write_csv(self.output/"manifests"/"artifact_manifest.csv",sorted(self.artifacts.values(),key=lambda x:x["package_path"]))
        write_csv(self.output/"manifests"/"excluded_files.csv",self.skipped)

        orig=self.validation_stats("validation_results_50.csv"); rep=self.validation_stats("validation_results_46_repaired.csv")
        orig_rows=read_rows(self.source/"task_selection"/"validation_results_50.csv")
        rep_rows=read_rows(self.source/"task_selection"/"validation_results_46_repaired.csv")
        orig_notrun_generated=sum(str(r.get("buggy_status","")).upper()=="NOT_RUN" and int(float(r.get("generated_tests") or 0))>0 for r in orig_rows)
        rep_notrun_generated=sum(str(r.get("buggy_status","")).upper()=="NOT_RUN" and int(float(r.get("generated_tests") or 0))>0 for r in rep_rows)
        rep_notrun_no_test=sum(str(r.get("buggy_status","")).upper()=="NOT_RUN" and int(float(r.get("generated_tests") or 0))==0 for r in rep_rows)
        orig_notrun_ids=[r.get("instance_id","") for r in orig_rows if str(r.get("buggy_status","")).upper()=="NOT_RUN"]
        rep_notrun_generated_ids=[r.get("instance_id","") for r in rep_rows if str(r.get("buggy_status","")).upper()=="NOT_RUN" and int(float(r.get("generated_tests") or 0))>0]
        rep_notrun_no_test_ids=[r.get("instance_id","") for r in rep_rows if str(r.get("buggy_status","")).upper()=="NOT_RUN" and int(float(r.get("generated_tests") or 0))==0]
        ready=read_rows(self.source/"task_selection"/"generation_ready_summary_50.csv")
        not_ready_ids=[r.get("instance_id","") for r in ready if str(r.get("ready_for_validation","")).lower()!="true"]
        ready_n=sum(str(x.get("ready_for_validation","")).lower()=="true" for x in ready)
        generated_orig=sum(1 for tid in local for d in self.matches("outputs_50",tid) if (d/"generated_test.py").is_file())
        generated_rep=sum(1 for tid in self.all_ids for d in self.matches("outputs_50_repaired",tid) if (d/"generated_test.py").is_file())
        reruns=sum(1 for tid in local for d in self.matches("outputs_50_rerun",tid) if (d/"generated_test.py").is_file())
        lines=["# SWE-bench 50 replication package", "", "## Original LOCAL 50-task evaluation",
               f"- Original selected tasks: {len(local)}",f"- Ready-for-validation rows in generation readiness audit: {ready_n}/{len(ready)}",
               f"- Original generated test files found: {generated_orig}",f"- Generated test cases recorded in original validation CSV: {orig['generated_tests']}",
               f"- Valid regression tests: {orig['valid']}",f"- Not-run tasks: {orig['not_run']}",
               f"- Original not-run task IDs: {', '.join(orig_notrun_ids)}","",
               "## Repaired variant (kept separate)",f"- Unique IDs in repaired validation CSV: {rep['unique']}",
               f"- IDs shared with original LOCAL 50: {len(set(local)&repaired)}",f"- Replacement IDs outside original LOCAL 50: {len(repaired-set(local))}",
               f"- COMPLETE candidate IDs: {len(complete)} (source: {self.complete_source or 'not available'})",
               f"- Original LOCAL 50 / COMPLETE candidate overlap: {len(set(local)&complete)}",
               f"- Repaired generated test files found: {generated_rep}",f"- Generated test cases recorded: {rep['generated_tests']}",
               f"- Valid regression tests: {rep['valid']}",f"- Not-run tasks: {rep['not_run']}",
               f"- Not-run with generated tests but missing base commit/patch: {rep_notrun_generated}",
               f"- Not-run with no generated test: {rep_notrun_no_test}","",
               "## Rerun subset",f"- Rerun generated test files found: {reruns}","",
               "## Interpretation and packaging notes",
               "- Original LOCAL 50 and repaired-variant results are kept separate; no result rows are merged.",
               "- A generated test file is not equivalent to a validated regression test.",
               "- The repaired validation CSV filename contains '46', but the archived file has its own row/ID count; see cohort_reconciliation.csv.",
               f"- COMPLETE candidate cohort source: {self.complete_source or 'not found'}. If directory names were used, the original COMPLETE CSV was absent from the supplied archive.",
               "- Task inputs, generation outputs, raw logs, and validation stdout/stderr/patch evidence are included where present.",
               "- Local absolute paths are redacted. Full repository clones are not copied; use public repositories and recorded base commits where available.",
               "- The original 50 tasks are retained even when generation or validation was not possible.",""]
        (self.output/"README.md").write_text("\n".join(lines),encoding="utf-8")

        audit_lines=["# Detailed dataset audit","",
            "## Original LOCAL 50","",
            f"- Generation-ready: {ready_n}/{len(ready)}",
            f"- Not-ready task IDs: {', '.join(not_ready_ids)}",
            f"- Original generated test files: {generated_orig}",
            f"- Original validation rows: {orig['rows']} (unique IDs: {orig['unique']})",
            f"- Generated test cases: {orig['generated_tests']}",
            f"- Valid regression tests: {orig['valid']}",
            f"- Not-run IDs: {', '.join(orig_notrun_ids)}","",
            "## Repaired variant","",
            f"- Validation rows: {rep['rows']} (unique IDs: {rep['unique']})",
            f"- Shared with original LOCAL 50: {len(set(local)&repaired)}",
            f"- Replacement IDs: {', '.join(sorted(repaired-set(local)))}",
            f"- Generated test files found: {generated_rep}",
            f"- Generated test cases recorded: {rep['generated_tests']}",
            f"- Valid regression tests: {rep['valid']}",
            f"- Not-run with generated tests but missing base commit/patch ({len(rep_notrun_generated_ids)}): {', '.join(rep_notrun_generated_ids)}",
            f"- Not-run with no generated test ({len(rep_notrun_no_test_ids)}): {', '.join(rep_notrun_no_test_ids)}","",
            "## COMPLETE candidate cohort","",
            f"- Candidate IDs: {len(complete)}",
            f"- Overlap with original LOCAL 50: {len(set(local)&complete)}",
            f"- Candidate IDs outside original LOCAL 50: {len(complete-set(local))}",
            f"- Candidate-set source: {self.complete_source or 'not available'}","",
            "## Important interpretation","",
            "The original validation result and repaired-variant result are separate experiment records. A generated test without a usable base commit and patch cannot be counted as a validated regression test. The four PVLib stderr records are inconsistent with the current metadata and are documented separately.",""]
        (self.output/"DATASET_AUDIT.md").write_text("\n".join(audit_lines),encoding="utf-8")

        # Explain the known PVLib metadata/log inconsistency without guessing.
        pv=["# PVLib generation diagnostics","","Current metadata and archived stderr do not agree; both are preserved as evidence.",""]
        pv_ids=["pvlib__pvlib-python-1072","pvlib__pvlib-python-1154","pvlib__pvlib-python-1707","pvlib__pvlib-python-1854"]
        for tid in pv_ids:
            pv += [f"## {tid}"]
            ds=self.matches("real_project_tasks_50",tid)
            if ds:
                d=ds[0]; mp=d/"metadata.json"; issue=d/"issue.md"
                if mp.exists():
                    m=json.loads(mp.read_text(encoding="utf-8")); pv += [f"- metadata status: `{m.get('status','')}`",f"- repo_path key/string present: `{bool(m.get('repo_path'))}`",f"- base_commit present: `{bool(m.get('base_commit'))}`",f"- issue.md bytes: `{issue.stat().st_size if issue.exists() else 'missing'}`"]
            for ld in self.matches("run_logs_50",tid):
                for fn in ("generation_stdout.txt","generation_stderr.txt","returncode.txt"):
                    f=ld/fn
                    if f.exists():
                        txt=redact_text(f.read_text(encoding="utf-8",errors="replace"))
                        pv += [f"- {fn} ({f.stat().st_size} bytes)","```text",txt[:6000] if txt.strip() else "[EMPTY]","```"]
            pv.append("")
        pv += ["## Caution","The current task metadata in the uploaded archive has a repo_path string, but the records are marked SKIPPED_REPO_NOT_AVAILABLE, have empty base_commit values, and have one-byte issue files. The recorded stderr says the metadata does not contain repo_path. This is inconsistent; verify the exact task_dir passed to the generation command before attributing a root cause.",""]
        (self.output/"diagnostics").mkdir(parents=True,exist_ok=True)
        (self.output/"diagnostics"/"PVLIB_GENERATION_DIAGNOSTICS.md").write_text("\n".join(pv),encoding="utf-8")

    def dry_run(self):
        print("WORKSPACE:",self.workspace); print("SOURCE:",self.source); print("OUTPUT:",self.output)
        print("Original LOCAL tasks:",len(self.original_ids),"| repaired validation IDs:",len(self.repaired_ids),"| COMPLETE candidate IDs:",len(self.complete_ids))
        for rn in INPUT_ROOTS+GENERATION_ROOTS+VALIDATION_ROOTS:
            n=sum(bool(self.matches(rn,tid)) for tid in self.original_ids)
            print(f"{rn}: {n}/{len(self.original_ids)} original IDs have matching direct task directories")

    def build(self):
        self.output.mkdir(parents=True,exist_ok=True)
        self.copy_shared()
        for i,tid in enumerate(self.original_ids,1): self.build_one_task(i,tid,True)
        for tid in sorted(self.repaired_ids-set(self.original_ids)): self.build_one_task(0,tid,False)
        # Preserve the full alternative input cohorts as separate evidence.
        for rn,destname in [("real_project_tasks_50_complete","COMPLETE_candidate_50"),("real_project_tasks_50_repaired","REPAIRED_variant_50")]:
            src=self.source/rn
            if src.is_dir():
                for d in sorted(src.iterdir()):
                    if d.is_dir() and not d.is_symlink(): self.copy_tree(d,self.output/"cohort_variants"/destname/d.name,"cohort_variant_input")
        self.copy_scripts(); self.write_reports()
        print("\nPACKAGE UPDATED:",self.output)
        print("Task manifest rows:",len(self.task_manifest),"| artifacts:",len(self.artifacts),"| skipped:",len(self.skipped))
        print("Original experiment files were not modified.")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--workspace-root",default="~/ScenarioGenerated")
    ap.add_argument("--source-root",default=None)
    ap.add_argument("--output-dir",default=None)
    ap.add_argument("--build",action="store_true",help="perform package copy; default is dry-run")
    ap.add_argument("--resume",action="store_true",help="allow updating an existing package folder; never deletes it")
    a=ap.parse_args(); ws=Path(a.workspace_root).expanduser().resolve()
    src=Path(a.source_root).expanduser().resolve() if a.source_root else ws/"Real_project_validation"
    out=Path(a.output_dir).expanduser().resolve() if a.output_dir else src/"SWEbench_50_replication"
    b=Builder(ws,src,out); b.load(); b.index_roots(); b.dry_run()
    if not a.build:
        print("DRY RUN ONLY: no files copied or modified.")
        if out.exists(): print("Existing output detected. Use --build --resume to complete it safely.")
        return
    if out.exists() and not a.resume: raise FileExistsError(f"Output exists: {out}. Use --resume; nothing was changed.")
    b.build()
if __name__=="__main__": main()
