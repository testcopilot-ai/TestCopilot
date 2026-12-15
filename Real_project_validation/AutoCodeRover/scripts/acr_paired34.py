#!/usr/bin/env python3
"""Run the locked 34-task ACR replay and paired analysis, offline.
Usage: python acr_paired34.py run; python acr_paired34.py analyze --out PATH
The output is an evidence package, not a claim of semantic correctness.
"""
import argparse, csv, hashlib, json, math, os, random, shutil, subprocess, sys, tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path.home() / 'ScenarioGenerated'
ACR = ROOT / 'auto-code-rover'
RV = ROOT / 'Real_project_validation'
MANIFEST = ACR / 'final_matched_cohort/final_matched_34_evaluation.jsonl'
ARCHIVE = RV / 'TestCopilot_v4_final_consolidated_37_01/final_validation_summary.json'
EXCLUSIONS = ACR / 'final_matched_cohort/final_matched_34_exclusions.json'

def sha(b): return hashlib.sha256(b).hexdigest()
def loadlines(p): return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def dump(p, x): p.write_text(json.dumps(x, indent=2, ensure_ascii=False) + '\n')
def writecsv(p, rows, fields):
    with p.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def command(cmd, cwd, log, timeout=300, env=None):
    cmd = list(map(str, cmd))
    with log.open('w', encoding='utf-8') as f:
        f.write('$ ' + repr(cmd) + '\n'); f.flush()
        try:
            p=subprocess.run(cmd,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
            return p.returncode
        except subprocess.TimeoutExpired:
            f.write('\n[TIMEOUT]\n'); return 124
        except OSError as e:
            f.write('\n[OS ERROR] '+str(e)+'\n'); return 125

def require(ok, msg):
    if not ok: raise RuntimeError(msg)

def pytest_result(rc, xml):
    r={'rc':rc,'passed':[],'failed':[],'errors':[],'skipped':[],'status':'UNRESOLVED'}
    if not xml.is_file(): return r
    try:
        for t in ET.parse(xml).getroot().iter('testcase'):
            name=t.get('classname','')+'::'+t.get('name','')
            for tag, key in [('error','errors'),('failure','failed'),('skipped','skipped')]:
                if t.find(tag) is not None: r[key].append(name); break
            else: r['passed'].append(name)
    except ET.ParseError: return r
    if r['errors']: return r
    if rc==0 and r['passed']: r['status']='PASS'
    elif rc==1 and r['failed']: r['status']='FAIL'
    return r

def classify(b,f):
    if 'UNRESOLVED' in (b['status'],f['status']): return 'UNRESOLVED',None
    ids=lambda x: set(x['passed']+x['failed']+x['skipped']+x['errors'])
    if ids(b)!=ids(f): return 'UNRESOLVED_TEST_ID_MISMATCH',None
    if b['status']=='FAIL' and f['status']=='PASS':
        # Require every failed test to pass, and identical collected IDs.
        if set(b['failed']) <= set(f['passed']):
            return 'REGRESSION_CANDIDATE',1
        return 'UNRESOLVED_TEST_ID_MISMATCH',None
    return 'NO_STRICT_REGRESSION',0

def run(out):
    rows=loadlines(MANIFEST)
    require(len(rows)==34 and len({r['task_id'] for r in rows})==34,'Expected exactly 34 distinct locked tasks')
    require(Counter(str(r['testcopilot_valid_regression']).upper() for r in rows)=={'TRUE':17,'FALSE':17},'Unexpected TestCopilot outcomes')
    raw=json.loads(ARCHIVE.read_text()); require(isinstance(raw,list),'Unexpected archive format')
    tc={r['task_id']:r for r in raw}
    out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/'acr_paired34.py')
    shutil.copy2(EXCLUSIONS,out/'metadata_exclusions_9.json')
    for name in ('testcopilot_only_7.jsonl','autocoderover_only_7.jsonl'):
        # Publish only IDs, not absolute paths or raw metadata.
        p=MANIFEST.parent/name
        if p.exists(): dump(out/(name.replace('.jsonl','_ids.json')), [x.get('task_id',x.get('instance_id')) for x in loadlines(p)])
    public=[]; results=[]
    for r in rows:
        task=r['task_id']; t=tc.get(task,{})
        public.append({'task_id':task,'repo':r['repo'],'base_commit':r['base_commit'],
                       'developer_patch_sha256':sha(r['developer_patch'].encode()),
                       'testcopilot_valid_regression':r['testcopilot_valid_regression'],
                       'testcopilot_task_status':r['testcopilot_task_status'],
                       'recorded_runner':t.get('runner')})
    dump(out/'locked_cohort_34.json',public)
    git_env=os.environ.copy(); git_env.update(GIT_TERMINAL_PROMPT='0', GIT_NO_LAZY_FETCH='1')
    for i,r in enumerate(rows,1):
        task=r['task_id']; t=tc.get(task,{})
        d=out/'tasks'/task; d.mkdir(parents=True)
        result={'task_id':task,'repo':r['repo'],'tc_success':int(str(r['testcopilot_valid_regression']).upper()=='TRUE'),
                'acr_success':None,'status':'UNRESOLVED','base_commit':r['base_commit']}
        print(f'[{i}/34] {task}',flush=True)
        repo=Path(r['repo_path']).resolve()
        scratch=None; active=[]
        try:
            test=Path(r['acr_test_path']).read_bytes(); patch=r['developer_patch'].encode()
            (d/'original_acr_test.py').write_bytes(test); (d/'official.patch').write_bytes(patch)
            result.update(test_sha256=sha(test),patch_sha256=sha(patch))
            require(t,'No archived TestCopilot validation record')
            require(t.get('base_commit')==r['base_commit'],'Base commit differs from archived TestCopilot record')
            require(t.get('official_patch_sha256')==sha(patch),'Patch hash missing or differs from TestCopilot record')
            py=Path(t.get('python_executable') or '/nonexistent'); result['python_environment']=py.parent.parent.name
            require(py.is_file(),'Archived interpreter unavailable')
            # Never silently substitute a different test harness.
            result['recorded_runner']=t.get('runner')
            require(t.get('runner')=='pytest','Non-pytest archived runner: requires matching harness replay')
            require(shutil.disk_usage(ACR).free > 2*1024**3,'Less than 2 GiB free: stop creating worktrees')
            scratch=Path(tempfile.mkdtemp(prefix='acr34_work_',dir=ACR))
            for side in ('buggy','fixed'):
                wd=scratch/side; log=d/side; log.mkdir()
                active.append(wd)
                rc=command(['git','-C',repo,'worktree','add','--detach',wd,r['base_commit']],ACR,log/'checkout.log',300,git_env)
                require(rc==0,'Worktree checkout failed: '+side)
                rc=command(['git','rev-parse','HEAD'],wd,log/'head.log',30,git_env)
                require(rc==0 and (log/'head.log').read_text().splitlines()[-1].strip()==r['base_commit'],'Checkout revision mismatch')
                if side=='fixed':
                    require(command(['git','apply','--check',d/'official.patch'],wd,log/'patch_check.log',60,git_env)==0,'Patch check failed')
                    require(command(['git','apply',d/'official.patch'],wd,log/'patch_apply.log',60,git_env)==0,'Patch application failed')
                    require(command(['git','diff','--binary'],wd,log/'applied_diff.log',60,git_env)==0,'Cannot record applied diff')
                # Identical filename and bytes, in repository context.
                target=wd/'tests/testcopilot_generated/test_acr_generated.py'
                require(not target.exists(),'Generated test destination already exists')
                target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(test)
                env=os.environ.copy(); env.pop('PYTHONHOME',None); env.pop('PYTEST_ADDOPTS',None)
                env['PYTHONPATH']=os.pathsep.join(map(str,[wd,wd/'src',wd/'lib']))
                env['PATH']=str(py.parent)+os.pathsep+env.get('PATH',''); env['CONDA_PREFIX']=str(py.parent.parent)
                env['PYTHONDONTWRITEBYTECODE']='1'; env['MPLBACKEND']='Agg'
                # Log interpreter + installed dependencies (no installation).
                command([py,'--version'],wd,log/'python.log',30,env)
                command([py,'-m','pip','freeze'],wd,log/'dependencies.log',60,env)
                # Check that the package imports from the actual worktree, not an installed copy.
                pkg=r['repo'].split('/')[-1].replace('-','_')
                code="import importlib,pathlib,sys; m=importlib.import_module(sys.argv[1]); p=pathlib.Path(m.__file__).resolve(); print(p); assert pathlib.Path(sys.argv[2]).resolve() in p.parents, 'not imported from checkout'"
                require(command([py,'-c',code,pkg,wd],wd,log/'source_import.log',120,env)==0,'Project import/build failed: '+side)
                rc=command([py,'-m','pytest','-q','-p','no:cacheprovider',f'--junitxml={log / "junit.xml"}',target],wd,log/'pytest.log',300,env)
                result[side]=pytest_result(rc,log/'junit.xml')
            result['status'],result['acr_success']=classify(result['buggy'],result['fixed'])
        except Exception as e:
            result['error']=str(e)
        finally:
            # Delete only temporary worktrees created by this invocation; keep all evidence.
            for side,wd in enumerate(reversed(active)):
                if wd.exists():
                    rc=command(['git','-C',repo,'worktree','remove','--force',wd],ACR,d/f'cleanup_{side}.log',120,git_env)
                    if rc: result.setdefault('cleanup_warnings',[]).append(str(wd))
            if scratch and scratch.exists():
                try: scratch.rmdir()
                except OSError: pass
            dump(d/'summary.json',result); results.append(result); dump(out/'task_results.json',results)
        print('  ',result['status'],result.get('error',''),flush=True)
    analyze(out)

def p_exact(b,c):
    n=b+c
    return min(1.0,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n) if n else 1.0

def stats(pairs):
    n=len(pairs)
    if not n:return {'n':0,'p_value':None}
    a=sum(t==1 and s==1 for t,s in pairs); b=sum(t==1 and s==0 for t,s in pairs)
    c=sum(t==0 and s==1 for t,s in pairs); d=n-a-b-c
    dif=[t-s for t,s in pairs]; rng=random.Random(42)
    boot=sorted(sum(rng.choices(dif,k=n))/n for _ in range(10000))
    return {'n':n,'both_success':a,'tc_only':b,'acr_only':c,'neither':d,'tc_valid':a+b,'acr_valid':a+c,
            'tc_rate':(a+b)/n,'acr_rate':(a+c)/n,'difference_percentage_points':100*(b-c)/n,
            'mcnemar_exact_two_sided_p':p_exact(b,c),'paired_percentile_bootstrap_95ci_pp':[100*boot[249],100*boot[9749]],
            'bootstrap_replicates':10000,'seed':42}

def analyze(out):
    cohort=json.loads((out/'locked_cohort_34.json').read_text()); results=json.loads((out/'task_results.json').read_text())
    byid={r['task_id']:r for r in results}; require(len(byid)==len(results),'Duplicate result IDs')
    review=out/'review_decisions.csv'
    fields=['task_id','status','acr_success','decision','reason']
    if not review.exists():
        writecsv(review,[{'task_id':r['task_id'],'status':r['status'],'acr_success':r['acr_success'],'decision':'','reason':''} for r in results],fields)
    with review.open(newline='') as f: decisions={r['task_id']:r for r in csv.DictReader(f)}
    pairs=[]; provisional=[]; rows=[]; unknown=[]
    for item in cohort:
        task=item['task_id']; t=int(str(item['testcopilot_valid_regression']).upper()=='TRUE'); r=byid.get(task,{})
        s=r.get('acr_success'); dec=decisions.get(task,{})
        choice=dec.get('decision','').strip().upper(); reason=dec.get('reason','').strip()
        if s in (0,1): provisional.append((t,s))
        final=None
        # Review required for candidates and any attempt to convert unresolved into a method failure.
        if s==0 and choice=='' and r.get('buggy',{}).get('status')=='PASS' and r.get('fixed',{}).get('status')=='PASS': final=0
        elif choice=='CONFIRM' and s in (0,1) and reason: final=s
        elif choice=='INVALID_GENERATION' and reason: final=0
        elif choice not in ('','CONFIRM','INVALID_GENERATION','UNRESOLVED'): raise ValueError('Invalid review decision: '+task)
        if final is None: unknown.append(t)
        else: pairs.append((t,final))
        rows.append({'task_id':task,'repo':item['repo'],'tc_success':t,'acr_mechanical_success':s,'acr_reviewed_success':final,
                     'status':r.get('status','NOT_RUN'),'buggy_rc':r.get('buggy',{}).get('rc'),'fixed_rc':r.get('fixed',{}).get('rc'),
                     'error':r.get('error',''),'review_decision':choice,'review_reason':reason})
    writecsv(out/'paired_task_level_results.csv',rows,list(rows[0]))
    # All-cohort bounds: enumerate possible binary outcomes for genuinely unresolved tasks.
    nt=sum(unknown); nf=len(unknown)-nt; known=stats(pairs); bounds=[]
    if pairs or unknown:
        kb=sum(t==1 and s==0 for t,s in pairs); kc=sum(t==0 and s==1 for t,s in pairs)
        for badd in range(nt+1):
            for cadd in range(nf+1):
                b,c=kb+badd,kc+cadd; bounds.append((p_exact(b,c),100*(b-c)/len(cohort)))
    report={'target_n':len(cohort),'testcopilot_valid_target':sum(x['tc_success'] for x in rows),'status_counts':dict(Counter(x['status'] for x in rows)),
            'provisional_mechanical_complete_case':stats(provisional),'reviewed_complete_case':known,'unresolved_or_unreviewed':len(unknown),
            'all_cohort_sensitivity_bounds':{'p_range':[min(x[0] for x in bounds),max(x[0] for x in bounds)],'difference_pp_range':[min(x[1] for x in bounds),max(x[1] for x in bounds)]} if bounds else None,
            'caution':'Complete-case results are conditional on determinate outcomes, not full-cohort evidence. Sensitivity bounds are not observed tests. Bootstrap assumes exchangeable tasks; repository clustering and curated sampling limit inference. Historical ACR generation provenance and equivalent harness must be audited before publication.'}
    dump(out/'statistical_summary.json',report)
    (out/'README.md').write_text('''# Paired real-project validation (34 target tasks)

This replay uses the intersection of two historical 50-task cohorts (43 IDs), restricted to the 34 with available commit and developer-patch metadata. Nine matched tasks lack both fields; seven IDs are unique to each historical cohort. The original 50-task TestCopilot cohort was curated after observing outcomes; this subset is retrospective and does not establish outcome-independent sampling.

The runner checks the archived TestCopilot commit and patch hash, reuses its recorded Python interpreter for pytest-compatible tasks, and evaluates the unchanged archived ACR test in separate Git worktrees. Other runners, build failures, collection errors and unverified revisions are unresolved. No generation is performed. Historical generation provenance and exact harness equivalence need confirmation.

## Files
- `locked_cohort_34.json`: task IDs, commits, patch hashes and TestCopilot outcomes.
- `metadata_exclusions_9.json` and `*_only_7_ids.json`: scope exclusions.
- `tasks/`: original tests, patches, logs, XML and per-task summaries.
- `paired_task_level_results.csv`: task-level outcomes and review decisions.
- `statistical_summary.json`: mechanical and reviewed complete-case results and full-target sensitivity bounds.
- `review_decisions.csv`: enter CONFIRM for a reviewed determinate outcome, INVALID_GENERATION for a documented method-caused failure, or UNRESOLVED for an infrastructure failure; include evidence in reason. Do not mark missing infrastructure as method failure.

Recompute with `python acr_paired34.py analyze --out <this-directory>`. The exact two-sided McNemar test uses discordant pairs; paired percentile bootstrap uses 10,000 resamples, seed 42. Complete-case estimates apply only to included pairs; bootstrap treats tasks as exchangeable and does not adjust for repository clustering. Review all logs for secrets and license restrictions before publishing. Do not report provisional results as final.
''')
    print(json.dumps(report,indent=2)); print('OUTPUT:',out)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['run','analyze']); ap.add_argument('--out',type=Path); args=ap.parse_args()
    out=(args.out or ACR/('acr_paired34_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if args.mode=='run': run(out)
    else:
        require(args.out is not None,'analyze requires --out'); analyze(out)
