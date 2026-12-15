#!/usr/bin/env python3
"""Resume the exact V2 ACR replay. Preserve all existing artifacts and tests.
Default: local exact-commit fetch only. --allow-remote-fetch permits fetching the
same locked commit from the public upstream into a NEW disposable repository.
No TestCopilot reruns, package installs into existing environments, or test edits.
"""
import argparse, collections, hashlib, importlib.util, json, os, re, shutil, sys, tempfile
from pathlib import Path
from datetime import datetime

PREVIOUS='acr_replay_v2_20261212_154246_126792'
EXPECTED={'acr_replay_v2.py':'22cf1544e44b3f4280cd95292b82c38b3be073f3dce899fb7f13b6b1dc702a84', 'task_results.json':'f21ceb5a5b21bcc5efd85b1693a65cd5b1acc73be678c5c91fc283a9f2325e1e', 'environment_mapping.json':'daddf01cc583585e33eea4a73bda321f75c7cbb81f9162d695a1da666b984faf'}
CLONE_IDS={'astropy__astropy-13306','django__django-16693','matplotlib__matplotlib-13908','mwaskom__seaborn-3407','pallets__flask-4074','psf__requests-4106'}
ID_TASK='psf__requests-1724'
DJANGO_LOADER_ERRORS={'django__django-10853','django__django-13824','django__django-15744'}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2)+'\n')

def load_v2(prior):
    for n,h in EXPECTED.items(): need(sha(prior/n)==h,'V2 evidence changed: '+n)
    spec=importlib.util.spec_from_file_location('acr_v2_locked',prior/'acr_replay_v2.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def normalized_ids(ids,task,side):
    # Only strip the exact scratch checkout prefix from the generated module ID.
    marker='tests.testcopilot_generated.test_generated_'+task.replace('-','_')
    result={}
    for key,val in ids.items():
        cls,sep,name=key.partition('::');need(sep and name,'Malformed test ID: '+key)
        pos=cls.find(marker);need(pos>=0,'Unexpected test module: '+key)
        prefix=cls[:pos]
        if prefix: need(prefix.endswith('.'+side+'.'),'Unexpected checkout prefix: '+prefix)
        k=cls[pos:]+'::'+name;need(k not in result,'Normalized test ID collision: '+k);result[k]=val
    return result

def recover_id_case(v2,prior,old):
    d=prior/'tasks'/ID_TASK; b=read(d/'buggy/execution.json');f=read(d/'fixed/execution.json')
    for side,s in [('buggy',b),('fixed',f)]:
        need(s['test_sha256']==old['test_sha256'] and s['python']==old['python'],'Archived test/interpreter mismatch')
        need(s['ids']==v2.junit(d/side/'junit.xml'),'Archived JUnit mismatch')
        need(s['status']=='PASS' and s['returncode']==0,'Expected successful execution')
        need(len(s['ids'])==11 and set(s['ids'].values())=={'pass'},'Expected eleven passing tests')
        s['ids']=normalized_ids(s['ids'],ID_TASK,side)
    value,reason=v2.classify(b,f);need(value==0,'Unexpected corrected classification: '+reason)
    return {**old,'acr_success':0,'status':'NO_STRICT_REGRESSION','reason':'Archived JUnit: same 11 passing test IDs on both sides after removing only checkout prefix; no rerun.','evidence_origin':'V2 archived JUnit, normalized IDs'}, {'buggy':b,'fixed':f}

def correct_loader_errors(prior,result):
    # unittest's synthetic _FailedTest is not an executed test case.
    for t in sorted(DJANGO_LOADER_ERRORS):
        old=result[t]
        for side in ('buggy','fixed'):
            s=read(prior/'tasks'/t/side/'execution.json')
            need(s['test_sha256']==old['test_sha256'] and s['python']==old['python'],'Archived test/interpreter mismatch: '+t)
            need(s['ids'] and all('unittest.loader._FailedTest' in k and v=='error' for k,v in s['ids'].items()),'Expected synthetic loader error: '+t)
        result[t]={**old,'acr_success':None,'status':'UNRESOLVED','buggy_status':'UNRESOLVED','fixed_status':'UNRESOLVED','reason':'Both archived runs contain only unittest.loader._FailedTest import errors, not executed test cases.','evidence_origin':'V2 archived loader-error correction'}

def fetch_exact(v2,p,tmp,d,allow_remote):
    # A shallow fetch avoids walking the entire partial clone history. The
    # source cache is never repaired or modified by this script.
    candidates=[('local',Path(p['source']).resolve().as_uri())]
    if allow_remote: candidates.append(('upstream','https://github.com/'+p['repo']+'.git'))
    failures=[]
    for kind,url in candidates:
        clone=tmp/('repo_'+kind);clone.mkdir()
        try:
            v2.git_ok(clone,'init','--quiet',log=d/(kind+'_init.log'))
            env=os.environ.copy();env.update(GIT_TERMINAL_PROMPT='0',GIT_OPTIONAL_LOCKS='0',GIT_NO_LAZY_FETCH='1')
            if kind=='upstream': env.pop('GIT_NO_LAZY_FETCH',None)
            rc,s=v2.command(['git','-C',clone,'fetch','--depth=1','--no-tags','--no-recurse-submodules',url,p['base_commit']],clone,env,600,d/(kind+'_fetch.log'))
            need(rc==0,kind+' exact-commit fetch failed: '+s[-500:])
            need(v2.git_ok(clone,'rev-parse','FETCH_HEAD')==p['base_commit'],'Fetched wrong commit')
            # Ensure the complete tree can be materialized before running tests.
            v2.git_ok(clone,'checkout','--detach',p['base_commit'],log=d/(kind+'_checkout_probe.log'),timeout=300)
            return clone,kind
        except Exception as e: failures.append(str(e))
    raise RuntimeError('; '.join(failures))

def retry(v2,r,p,old,d,runtime,allow_remote):
    t=r['task_id'];d.mkdir(parents=True);res={**old,'acr_success':None,'status':'UNRESOLVED','evidence_origin':'targeted retry'}
    try:
        # Do not repeat known-incompatible Seaborn alternate interpreter.
        if p['repo']=='mwaskom/seaborn':
            py=p['historical_python'];rc,s=v2.command([py,'-c','import matplotlib.cm as cm; assert hasattr(cm,"register_cmap")'],v2.ACR,v2.env_for(py),60,d/'historical_matplotlib_probe.log')
            need(rc==0,'Historical Matplotlib still unavailable/incompatible; no alternate-environment replay')
            p={**p,'python':py,'mode':'historical'};res.update(python=py,mode='historical')
        p={**p,'source':str(v2.source_for(r,v2.LOCK[t]))}
        need(shutil.disk_usage(d).free>2*1024**3,'Less than 2 GiB free')
        test=Path(r['acr_test_path']).read_bytes();patch=r['developer_patch'].encode()
        need(v2.sha(test)==p['test_sha256'] and v2.sha(patch)==p['patch_sha256'],'Locked artifact changed')
        (d/'original_acr_test.py').write_bytes(test);(d/'official.patch').write_bytes(patch)
        with tempfile.TemporaryDirectory(prefix='acr_retry_scratch_',dir=d) as temp:
            tmp=Path(temp);clone,kind=fetch_exact(v2,p,tmp,d,allow_remote);res['fetch_source']=kind
            sides={}
            for side in ('buggy','fixed'):
                wd=tmp/side;sd=d/side;scratch=tmp/(side+'_scratch');scratch.mkdir()
                try:
                    v2.git_ok(clone,'worktree','add','--detach',wd,p['base_commit'],log=d/(side+'_checkout.log'),timeout=300)
                    need(v2.git_ok(wd,'rev-parse','HEAD')==p['base_commit'],'Checkout mismatch')
                    if side=='fixed':
                        v2.git_ok(wd,'apply','--check',d/'official.patch',log=d/'patch_check.log');v2.git_ok(wd,'apply',d/'official.patch',log=d/'patch_apply.log')
                    s=v2.side_run(r,p,wd,sd,scratch,runtime)
                    if any('unittest.loader._FailedTest' in k for k in s['ids']):
                        s={**s,'status':'UNRESOLVED','reason':'Synthetic unittest loader error, not executed tests'}
                        dump(sd/'normalized_execution.json',s)
                    if p['runner']=='pytest' and s['status'] in ('PASS','TEST_FAILURE'):
                        # V2 sometimes reports unprefixed IDs, sometimes includes scratch path.
                        s={**s,'ids':normalized_ids(s['ids'],t,side)}
                        dump(sd/'normalized_execution.json',s)
                    sides[side]=s
                except Exception as e:
                    sides[side]={'status':'UNRESOLVED','ids':{},'reason':str(e)};sd.mkdir(exist_ok=True);dump(sd/'execution_error.json',sides[side])
            b,f=sides['buggy'],sides['fixed'];v,why=v2.classify(b,f)
            res.update(buggy_status=b['status'],fixed_status=f['status'],acr_success=v,status='REGRESSION_CANDIDATE' if v==1 else 'NO_STRICT_REGRESSION' if v==0 else 'UNRESOLVED',reason=why)
            if v is None: res['reason']+='; '+'; '.join(x.get('reason','') for x in sides.values())
    except Exception as e: res['reason']=str(e)
    dump(d/'summary.json',res);return res

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--allow-remote-fetch',action='store_true');ap.add_argument('--prior',type=Path,default=Path(__file__).resolve().parent/PREVIOUS);args=ap.parse_args()
    prior=args.prior.resolve();v2=load_v2(prior);rows=v2.load_manifest();byid={r['task_id']:r for r in rows};plan={p['task_id']:p for p in read(prior/'environment_mapping.json')};old=read(prior/'task_results.json');need(len(old)==34 and set(byid)=={r['task_id'] for r in old}==set(plan),'Cohort mismatch')
    need({r['task_id'] for r in old if r['status']=='UNRESOLVED' and 'git clone failed' in r['reason']}==CLONE_IDS,'Unexpected clone-failure set')
    runtime_path=v2.TOOLS/'buggy_runtime_v4.py';need(sha(runtime_path)==v2.RUNTIME_HASH,'Original runtime changed');sys.path.insert(0,str(v2.TOOLS));import buggy_runtime_v4 as runtime
    out=v2.ACR/('acr_targeted_retry_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir();shutil.copy2(__file__,out/'acr_retry_remaining.py');shutil.copy2(prior/'task_results.json',out/'v2_task_results.json');shutil.copy2(prior/'environment_mapping.json',out/'v2_environment_mapping.json');shutil.copytree(prior/'tasks',out/'v2_tasks');shutil.copy2(prior/'acr_replay_v2.py',out/'acr_replay_v2.py')
    result={r['task_id']:{**r,'evidence_origin':'unchanged V2'} for r in old}
    def save():
        rr=[result[r['task_id']] for r in old];dump(out/'task_results.json',rr);v2.csv_write(out/'paired_task_level_results.csv',rr);dump(out/'statistical_summary.json',v2.summarize(rr))
    correct_loader_errors(prior,result)
    result[ID_TASK],normalized=recover_id_case(v2,prior,result[ID_TASK]);dump(out/'requests_1724_normalized_ids.json',normalized);save();print('Recovered',ID_TASK,'from archived JUnit, no rerun',flush=True)
    for i,t in enumerate(sorted(CLONE_IDS),1):
        print(f'[{i}/6] {t}',flush=True);result[t]=retry(v2,byid[t],plan[t],result[t],out/'retries'/t,runtime,args.allow_remote_fetch);save();print(result[t]['status'],result[t]['reason'],flush=True)
    print(json.dumps(read(out/'statistical_summary.json'),indent=2),flush=True)
    print('OUTPUT:',out,flush=True);z=shutil.make_archive(str(v2.ROOT/('ACR_targeted_retry_evidence_'+out.name.split('acr_targeted_retry_',1)[1])),'zip',root_dir=out);print('UPLOAD:',z,flush=True)

if __name__=='__main__': main()
