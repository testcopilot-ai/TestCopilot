#!/usr/bin/env python3
"""Recover task-specific historical TC execution settings and replay only frozen ACR tests.
Plan is read-only. Run writes only a new ACR output tree, except the original
compiled-project editable builds in the existing dedicated compatibility envs.
No generation, dependency installation, new environment, or TC test execution.
"""
import argparse, collections, csv, hashlib, importlib, json, math, os, random, shutil, subprocess, sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

ROOT = Path.home() / 'ScenarioGenerated'
RV = ROOT / 'Real_project_validation'
ACR = ROOT / 'auto-code-rover'
MANIFEST = ACR / 'final_matched_cohort/final_matched_34_evaluation.jsonl'
TOOLS = ROOT / 'tools/testcopilot_v4_env_recovery'
COMPILED = {'astropy/astropy':'astropy', 'matplotlib/matplotlib':'matplotlib'}
# Filled from the uploaded original paired replay: lock both input hashes.
LOCK = {'astropy__astropy-13306': {'base_commit': 'b3fa7702635b260b008d391705c521fca7283761', 'patch_sha256': '3b586229843bb77a2e6c25373ebee3846ddca7ae093b0ffe8311d28638f0a1d3', 'test_sha256': '2bdb960ccd56fc26bd334eda6916e761161125bfe165881ad4e93db02fb1c1bf', 'tc_success': 1}, 'astropy__astropy-14702': {'base_commit': 'b3b8295c4b0478558bd0e4c6ec28bf16b90880b8', 'patch_sha256': '67ccea60e6e429da6bba241a4217f7b1f816dc1294985e84e6c2a8c95e2c3368', 'test_sha256': '8b74a88730e6eeca47a3508b1b26cf7593875106ec54629f007781d7703affaf', 'tc_success': 1}, 'django__django-10853': {'base_commit': 'eefc9550fd3b8011cc12069eb700df09f25cc4d9', 'patch_sha256': '094abf968b8c4f119606b2208ab6499b71720ba37b8e73b22ce01c237f2908db', 'test_sha256': 'c448b2e200f352f6e6e861e74eed69d74517260c00ff6308e50b9f442e1c3aef', 'tc_success': 0}, 'django__django-12796': {'base_commit': '952afc166c8d79013b7181e35aab638145d2adc5', 'patch_sha256': '5af07487f200df54b36b7f740609a71c4f3a9904cf82eb7e8e3b51e94af9470b', 'test_sha256': '0590612ceb02e58f93e84996d5739d6ebae263cccaea13b2c0f515f77cc96c0c', 'tc_success': 1}, 'django__django-13824': {'base_commit': '74fd233b1433da8c68de636172ee1c9c6d1c08c9', 'patch_sha256': '9d34612fad84a438fc69d6acd5d4b51517c8289f55799de610ab592552772799', 'test_sha256': 'abcbab3646fff01cf5f3423ce2a5b077053946630d01fdac90c7ed0a8e950e0a', 'tc_success': 0}, 'django__django-15744': {'base_commit': '292f372768836e2aebc713064c5139e8067eebcb', 'patch_sha256': 'b130b254b7466393c38055f4c0674d67da08eb0f7ed448d787a46b69fd02ed71', 'test_sha256': '998d89302a610f9aba1dae2a8ddb2f53586fde35d0b15cdb78e6affb0e4207da', 'tc_success': 0}, 'django__django-16693': {'base_commit': '45ecd9acca9b36093e274f47b6877a5f79108d9e', 'patch_sha256': '546eac76659413e3e5bfbb34b0e7b7475e5b60f04e77eabc0e8b37dce3320c2d', 'test_sha256': '9ecde1d01d72fe10796a78f69adc20ce1154569af86f84af505575d2afad2f08', 'tc_success': 1}, 'matplotlib__matplotlib-13908': {'base_commit': 'dd18211687623c5fa57658990277440814d422f0', 'patch_sha256': '1fe89650df08f326ecc750535f5285f63164f3ecb71455c1699ffc3617319e07', 'test_sha256': '7c00d78290450ab42d36fc6bac08f91c2b5dc8ec9ec83bd652797abae98f7938', 'tc_success': 0}, 'matplotlib__matplotlib-13980': {'base_commit': '4236b571cb2f0b741c40788d471d3aa553421e7b', 'patch_sha256': '346438d622e68a048114b0a8835a91a31e142c4b6808625d1cb542d72d474692', 'test_sha256': 'e94890181fbd3f9e6fb0ed74e31f1e772477f9c96af4b8775af28b47756ab8ca', 'tc_success': 0}, 'matplotlib__matplotlib-22734': {'base_commit': 'a395083238625500dd3fa879e4976617d5353342', 'patch_sha256': 'fcc95e6fb9163636d4135c7b7b3759eb7b66e3e387e3f117997d927f4f720a5c', 'test_sha256': '606749cb57fe3826dfad25d7b3090205025cb38429c0f06d8f06d54f5251b091', 'tc_success': 0}, 'matplotlib__matplotlib-23198': {'base_commit': '3407cbc42f0e70595813e2b1816d432591558921', 'patch_sha256': '19d76839c9b5e2ab1f6fe17689f46fb9fca57ab4e3a5f47578117484a9340e12', 'test_sha256': '311cdbc109dbe2d29d0619b76ffe41bc7b33e458514c30cd85235e6f3681d26a', 'tc_success': 1}, 'matplotlib__matplotlib-25334': {'base_commit': '07c43e4a87130880b5a01eca16de492bb800c26e', 'patch_sha256': 'd1647d1b1aa61bebd94e92a09f78788a049d5fc6eba49d1d583b28e8600787e8', 'test_sha256': 'f0ae878471c0e6c2c31f1eee105fb1537ea6ea61f50cb58351c19ca5a6ec4747', 'tc_success': 0}, 'mwaskom__seaborn-2389': {'base_commit': 'bcdac5411a1b71ff8d4a2fd12a937c129513e79e', 'patch_sha256': '8c963cd941894c696827496053b08c1a4ab573feab13352bb16088a683c91fb4', 'test_sha256': '570671d1f0c59a2d2b879b615bf89059a9ff524071f9a4e6261b467432ac1d3e', 'tc_success': 0}, 'mwaskom__seaborn-2576': {'base_commit': '430c1bf1fcc690f0431e6fc87b481b7b43776594', 'patch_sha256': '7a249691654f52b734e8e62bb9fe7eb535c62b704f38ab09eb788153f4f2360d', 'test_sha256': '1dbbf779b011753a155bde7e4568276f7d0f5d979d7be8002b5505a6eea23c02', 'tc_success': 1}, 'mwaskom__seaborn-2848': {'base_commit': '94621cef29f80282436d73e8d2c0aa76dab81273', 'patch_sha256': 'c57a9e1c3469d1fa115576ec277fa828a7a5e4b32c41e3975bc5b426cf33048d', 'test_sha256': '4faa13c63241a0416338cca06faeb384f71d172ceafd208dd44138280a2949bb', 'tc_success': 0}, 'mwaskom__seaborn-2853': {'base_commit': 'a674a83cc894b5941a86d4c51ba2e57c632882c1', 'patch_sha256': '730b8283c9f6c205e69d5ac522e3be712880c9911bc22aabb255bf36e2266a6b', 'test_sha256': 'efa6df9e6d7ea4ea7bddd4f5a7427f4fa20db3e6d4774e24af1060f61177189c', 'tc_success': 1}, 'mwaskom__seaborn-3407': {'base_commit': '515286e02be3e4c0ff2ef4addb34a53c4a676ee4', 'patch_sha256': 'a1d60cf5bd6ca42f45bbd89aef9d736758cdf9ca4c81357efddf7fb78a942b1a', 'test_sha256': 'd00d2e0126f1443512cf10ed3c891df0275fabaaa64e32d496ea5d8cc9268849', 'tc_success': 1}, 'pallets__flask-4074': {'base_commit': 'a541c2ac8b05c2b23e11bd8540088fce1abc2373', 'patch_sha256': 'f0c7af037c3f9ab4f0d843f0dc564d2f36e5e7dd4d18c37f76bcca1657da8ad2', 'test_sha256': '3b5eae32dda3a13be6cad9d52aba2b6bcce829d0a09f54ee7d79330c00fa0f08', 'tc_success': 0}, 'pallets__flask-4575': {'base_commit': 'bd56d19b167822a9a23e2e9e2a07ccccc36baa8d', 'patch_sha256': 'dd1a0717038709801fe7f8c56412f2b62081cb36786df056229c79e69668a155', 'test_sha256': '247c36db1d9a82ade7301d6cd0ce2819b6766d72f1df48351a5e61a408fd519a', 'tc_success': 1}, 'pallets__flask-4992': {'base_commit': '4c288bc97ea371817199908d0d9b12de9dae327e', 'patch_sha256': 'db912cc1331807c9b0715766eb45a5fac8c4036a99dd54c9ce998b675d0d8697', 'test_sha256': '05175b70bfa122ec82bf8cc26dae03cc1d65d3b67ffde552df5f61e999a453d0', 'tc_success': 1}, 'pallets__flask-5014': {'base_commit': '7ee9ceb71e868944a46e1ff00b506772a53a4f1d', 'patch_sha256': '087d51d66413bfa35111ac0eca31f1db1636572702cfd967c428049b453f451d', 'test_sha256': '453f7f70a9f5812bafa72dd2c6aeee81da7c843624734e3e5f89b4e1ce81c599', 'tc_success': 0}, 'pallets__flask-5063': {'base_commit': '182ce3dd15dfa3537391c3efaf9c3ff407d134d4', 'patch_sha256': 'f9c1ef426acac91e34d551f80f34dfe27fc124ac316af71d70eec1764b4a6497', 'test_sha256': 'c5916ec1ba624b63de0840e17fde615be7f5b26014fbd6570604c888447d76be', 'tc_success': 1}, 'psf__requests-1724': {'base_commit': '1ba83c47ce7b177efe90d5f51f7760680f72eda0', 'patch_sha256': 'f02e7cb27f931afc59887bcd31705b7d8ad9a226b187b398262f202f605365df', 'test_sha256': '6c70fb247f6eb9bdc098ea72566d9e87e5186f14d5a6d04894b5dd4f0c1c498c', 'tc_success': 0}, 'psf__requests-3718': {'base_commit': 'ccabcf1fca906bfa6b65a3189c1c41061e6c1042', 'patch_sha256': 'fc860a6a0d680af6ecab10524be8d5dc6a001bc35caad036abb742219b2123b0', 'test_sha256': '9557cdb8b005b21bc857b4049dbbe08962a0215b10849f11548f4c0f71a370bc', 'tc_success': 1}, 'psf__requests-4106': {'base_commit': '2d763c90ae6ccee1a3c64bf70add776a2ba395ef', 'patch_sha256': '6bfffac5f989abac33fe801c79534c42e70507eda260db68f6df47a1c85dbb50', 'test_sha256': '61be23f38788835b678c9cc57014a7bdffaec4b4bd981cc6e3bfa023c57510de', 'tc_success': 1}, 'psf__requests-5087': {'base_commit': 'a4c18cd733f97b5659a29589432d8a39e7a0de87', 'patch_sha256': '7141ba699611d84daa0d55f68e4ff34f4ac671648df520ca7d88ed9bfa2902d2', 'test_sha256': '51623cb8850dcbf152abbaa17cc6eafcfa86b63a51897d5f91cae0eaf2c214ce', 'tc_success': 0}, 'pydata__xarray-3406': {'base_commit': 'fb0cf7b5fe56519a933ffcecbce9e9327fe236a6', 'patch_sha256': '75476b5ec08c23e5e9dce3fe9edb427bc59dfdd2cd75c1c3296feba122a9ad1c', 'test_sha256': '2b951ad9423950c02ad11163e2e72644379afd59815407f9c531aaf848636515', 'tc_success': 1}, 'pydata__xarray-3631': {'base_commit': 'c32e58b4fff72816c6b554db51509bea6a891cdc', 'patch_sha256': 'bba1c1fe46d949038f9b0949e7ef201da762546487387a3a55afde9422894add', 'test_sha256': '414a118f1bad5e61f8cab73303078ad6340fd6e33037deb55eb46a6d9eca98ab', 'tc_success': 0}, 'pydata__xarray-3905': {'base_commit': 'fb5fe79a2881055065cc2c0ed3f49f5448afdf32', 'patch_sha256': 'b7c50a1468bd1428ccb6f5ca9373d2ef36677862f2c3b981e4d7e80cb1e97b13', 'test_sha256': '83d0cf1a6f8ca9782bca0d6a0ba08575a0a087f57e261a7c3fd3d015b18a3f12', 'tc_success': 1}, 'pydata__xarray-7347': {'base_commit': '92e7cb5b21a6dee7f7333c66e41233205c543bc1', 'patch_sha256': '2170dfdedc2e635fef5b59b00f62192d2c182022f10c3ac9137b255b302dc18b', 'test_sha256': '1a7dafbebf21034a11bcf514fa5cc1a102f9a6b1ccefa647d62a2083d9cfe85b', 'tc_success': 1}, 'sympy__sympy-17103': {'base_commit': 'd85c30ef80cb6a4b9c53250bf4f549c8759b1141', 'patch_sha256': '43902da3120ef15328cf120a0245c07c064bccb225f7d738123a4a99f7179c08', 'test_sha256': '9b77dcc3fd3debddfbf63ff8111911f55215ea0338c028595fd31141ff387ab9', 'tc_success': 0}, 'sympy__sympy-17630': {'base_commit': '58e78209c8577b9890e957b624466e5beed7eb08', 'patch_sha256': 'd3bca3e20c8056ddd3473d79daaacd83a6bf0a7ede68a2dd2718e159a3207e9b', 'test_sha256': '421fb82962e57c475e26a770c5206f113c92b7acd96402ebbbc4832bd6c18b11', 'tc_success': 0}, 'sympy__sympy-18191': {'base_commit': '1923822ddf8265199dbd9ef9ce09641d3fd042b9', 'patch_sha256': '85f14a4bacdedaccc1afdd601f3f84187251c90a34311f2f31fbb2ef411a6a04', 'test_sha256': 'd8af647edbd74abdcb738b69b64c1a5c9eac4bb17b1924b51e93b0499e4c25ff', 'tc_success': 0}, 'sympy__sympy-21379': {'base_commit': '624217179aaf8d094e6ff75b7493ad1ee47599b0', 'patch_sha256': '471861242dd828605f96a8cf63411124cd1bb344a301d9f71bcf7806dc1e0baa', 'test_sha256': '38d17d05f80ed00c049abf21373784cad9326c81b102bc17cc9ebc7013f458fd', 'tc_success': 1}}

def digest(data): return hashlib.sha256(data).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def write_csv(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def same_path(a,b):
    return bool(a and b) and Path(a).resolve()==Path(b).resolve()

def manifest():
    rows=[json.loads(x) for x in MANIFEST.read_text().splitlines() if x.strip()]
    need(len(rows)==34 and set(x['task_id'] for x in rows)==set(LOCK),'Locked cohort differs from uploaded 34 tasks')
    for r in rows:
        t=r['task_id']; k=LOCK[t]
        need(r['base_commit']==k['base_commit'] and digest(r['developer_patch'].encode())==k['patch_sha256'],f'Commit/patch mismatch: {t}')
        need(int(str(r['testcopilot_valid_regression']).upper()=='TRUE')==k['tc_success'],f'TC outcome mismatch: {t}')
        need(digest(Path(r['acr_test_path']).read_bytes())==k['test_sha256'],f'Frozen ACR test hash mismatch: {t}')
    return rows

def historical_records():
    # Only historical TestCopilot validation directories; never inspect ACR outputs.
    for folder in sorted(RV.glob('TestCopilot_v4_*')):
        if not folder.is_dir() or folder.name.endswith(('compat_envs','manifest','config')): continue
        if folder.name in ('TestCopilot_v4_full37',): continue
        paths=[folder/'final_validation_summary.json']+sorted(folder.glob('*/result.json'))
        for p in paths:
            if not p.is_file(): continue
            try: data=read(p)
            except (ValueError,OSError): continue
            for rec in data if isinstance(data,list) else [data]:
                if isinstance(rec,dict) and rec.get('task_id') in LOCK:
                    yield p,rec

def side_determinate(s):
    c=s.get('counts') or {}
    return s.get('classification') in ('PASS','TEST_FAILURE') and int(c.get('tests') or 0)>0 and not int(c.get('errors') or 0) and (int(c.get('passed') or 0)+int(c.get('failures') or 0)>0)

def record_candidate(p,rec,r):
    if rec.get('task_id')!=r['task_id'] or rec.get('base_commit')!=r['base_commit'] or rec.get('official_patch_sha256')!=LOCK[r['task_id']]['patch_sha256']: return None
    if rec.get('repo') not in (None,'',r['repo']): return None
    b,f=rec.get('buggy') or {},rec.get('fixed') or {}
    bc,fc=b.get('command'),f.get('command')
    if not isinstance(bc,list) or not isinstance(fc,list) or not bc or not fc: return None
    py=str(bc[0]); runner=rec.get('runner')
    if not Path(py).is_absolute() or not same_path(py,fc[0]) or runner not in ('pytest','django'): return None
    if rec.get('python_executable') and not same_path(py,rec['python_executable']): return None
    if any(s.get('runner') not in (None,runner) for s in (b,f)): return None
    # Require actual commands and matching source/patch metadata, not a guessed repo mapping.
    source=rec.get('source_task_dir')
    if not source: return None
    try:
        meta=read(Path(source)/'metadata.json')
        if meta.get('base_commit')!=r['base_commit'] or digest(meta['patch'].encode())!=LOCK[r['task_id']]['patch_sha256']: return None
        if not same_path(meta.get('repo_path'),r['repo_path']): return None
    except (OSError,ValueError,KeyError,TypeError): return None
    compiled=r['repo'] in COMPILED
    dedicated=RV/'TestCopilot_v4_compat_envs'/COMPILED[r['repo']] if compiled else None
    # Compiled projects must use their dedicated historical env, never the shared all39 env.
    if compiled and not same_path(Path(py).parent.parent,dedicated): return None
    complete=side_determinate(b) and side_determinate(f)
    agrees=bool(rec.get('strict_valid'))==bool(LOCK[r['task_id']]['tc_success'])
    consolidated='final_consolidated' in str(p)
    # Prefer actual determinate original records over a consolidated record or failed attempt.
    # Ranking depends solely on historical TC evidence, never ACR outcomes.
    rank=(complete,agrees,not consolidated,p.stat().st_mtime_ns)
    return {'python':py,'runner':runner,'source_task_dir':source,'evidence':str(p),
            'historical_buggy':b.get('classification'),'historical_fixed':f.get('classification'),
            'historical_determinate':complete,'historical_matches_final_tc_label':agrees,'rank':rank}

def probe(py,code):
    env=os.environ.copy()
    for key in ('PYTHONPATH','PYTHONHOME','PYTEST_ADDOPTS'): env.pop(key,None)
    env.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
    try:
        p=subprocess.run([py,'-c',code],cwd=ACR,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
        return p.returncode,p.stdout[-3000:]
    except (OSError,subprocess.TimeoutExpired) as e: return 125,str(e)

def recover(rows):
    records=collections.defaultdict(list)
    for p,rec in historical_records(): records[rec['task_id']].append((p,rec))
    plan=[]; probes={}
    for r in rows:
        task=r['task_id']; candidates=[c for p,rec in records[task] if (c:=record_candidate(p,rec,r)) is not None]
        item={'task_id':task,'repo':r['repo'],'tc_success':LOCK[task]['tc_success'],'python':'','runner':'','source_task_dir':'','evidence':'','historical_buggy':'','historical_fixed':'','historical_determinate':False,'historical_matches_final_tc_label':False,'status':'BLOCKED','reason':''}
        if not candidates: item['reason']='No matching historical task-level execution record (commit, patch, commands, source and dedicated env required)'
        else:
            c=max(candidates,key=lambda x:x['rank']); c.pop('rank'); item.update(c)
            py=c['python']; runner=c['runner']
            if not os.access(py,os.X_OK): item['reason']='Recorded interpreter unavailable'
            else:
                code='import sys; print(sys.executable)'
                if runner=='pytest': code+='; import pytest; print(pytest.__version__)'
                if r['repo']=='mwaskom/seaborn': code+='; import matplotlib; print(matplotlib.__version__,matplotlib.__file__)'
                key=(py,code)
                if key not in probes: probes[key]=probe(py,code)
                rc,log=probes[key]
                if rc: item['reason']='Existing interpreter/dependency probe failed: '+log.replace('\n',' ')[-1200:]
                else: item['status']='READY'; item['reason']=''
        plan.append(item)
        print(f"{item['status']:7} {task:35} {item['runner']:7} {item['python']}",flush=True)
        if item['reason']: print('        '+item['reason'],flush=True)
    print('PLAN:',dict(collections.Counter(x['status'] for x in plan)),flush=True)
    return plan

def junit_ids(p):
    if not p.is_file(): return None
    try:
        d={}
        for t in ET.parse(p).getroot().iter('testcase'):
            k=(t.get('classname',''),t.get('name',''))
            if k in d: return None
            d[k]=next((x for x in ('error','failure','skipped') if t.find(x) is not None),'pass')
        return d or None
    except (OSError,ET.ParseError): return None

def classify(rec,target,expected):
    b,f=rec.get('buggy') or {},rec.get('fixed') or {}
    if not (side_determinate(b) and side_determinate(f)): return 'UNRESOLVED',None,'Execution/collection error or no executed tests'
    if b.get('test_sha256')!=expected or f.get('test_sha256')!=expected: return 'UNRESOLVED',None,'Executed test hash not verified'
    if rec['runner']=='pytest':
        bi,fi=junit_ids(target/'buggy/junit.xml'),junit_ids(target/'fixed/junit.xml')
        if not bi or not fi or set(bi)!=set(fi): return 'UNRESOLVED',None,'Missing or mismatched collected test IDs'
        if any(v=='error' for v in list(bi.values())+list(fi.values())): return 'UNRESOLVED',None,'JUnit error'
        if b['classification']=='TEST_FAILURE' and f['classification']=='PASS':
            if any(v=='failure' for v in bi.values()) and all(fi[k]=='pass' for k,v in bi.items() if v=='failure'):
                return 'REGRESSION_CANDIDATE',1,''
            return 'UNRESOLVED',None,'Buggy failures not all passed on fixed version'
    # Django: use the original TC runner's classification/counts and immutable test hash.
    # No claim of JUnit ID matching for Django.
    elif b['classification']=='TEST_FAILURE' and f['classification']=='PASS':
        if (b.get('counts') or {}).get('tests')!=(f.get('counts') or {}).get('tests'): return 'UNRESOLVED',None,'Django test counts differ'
        return 'REGRESSION_CANDIDATE',1,''
    return 'NO_STRICT_REGRESSION',0,''

def stats(rows):
    pairs=[(r['tc_success'],r['acr_success']) for r in rows if r['acr_success'] in (0,1)]
    n=len(pairs); a=sum(t==1 and s==1 for t,s in pairs); b=sum(t==1 and s==0 for t,s in pairs); c=sum(t==0 and s==1 for t,s in pairs); d=n-a-b-c
    p=lambda b,c: min(1.,2*sum(math.comb(b+c,i) for i in range(min(b,c)+1))/2**(b+c))
    ci=None
    if n:
        rng=random.Random(42); diff=[t-s for t,s in pairs]; boot=sorted(100*sum(rng.choices(diff,k=n))/n for _ in range(10000)); ci=[boot[249],boot[9749]]
    unknown=[r['tc_success'] for r in rows if r['acr_success'] is None]; u1=sum(unknown); u0=len(unknown)-u1
    bounds=[(p(b+i,c+j),100*(b+i-c-j)/len(rows)) for i in range(u1+1) for j in range(u0+1)]
    return {'target_n':len(rows),'determinate_n':n,'unresolved_n':len(unknown),'both_success':a,'tc_only':b,'acr_only':c,'neither':d,'tc_valid_determinate':a+b,'acr_valid_determinate':a+c,'difference_pp':100*(b-c)/n if n else None,'mcnemar_exact_two_sided_p':p(b,c) if n else None,'paired_bootstrap_95ci_pp':ci,'bootstrap_seed':42,'bootstrap_replicates':10000,'full_cohort_sensitivity_bounds':{'difference_pp':[min(x[1] for x in bounds),max(x[1] for x in bounds)],'p':[min(x[0] for x in bounds),max(x[0] for x in bounds)]},'note':'Mechanical complete-case analysis only; unresolved tasks are not failures. Historical cohort is retrospective. Django uses original runner counts, pytest uses matching JUnit IDs. No manual decisions.'}

def replay(rows,plan,out):
    sys.path.insert(0,str(TOOLS)); original=importlib.import_module('validate_offline_final_v4_env')
    need(hasattr(original,'validate_one'),'Original stage-3 validator not available')
    out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/'acr_recover_and_replay.py')
    dump(out/'environment_mapping.json',plan); write_csv(out/'environment_mapping.csv',plan)
    shutil.copy2(MANIFEST,out/'locked_manifest.jsonl')
    # Use original helper with a source-origin check before every actual execution.
    original_run=original.run_test_on_checkout
    current={}
    def checked_run(checkout,task_id,test,python,runner,target,timeout):
        repo=current['repo']; pkg=repo.split('/')[-1].replace('-','_')
        env=original.clean_execution_env(checkout)
        code="import importlib,pathlib,sys; m=importlib.import_module(sys.argv[1]); p=pathlib.Path(m.__file__).resolve(); print(p); assert pathlib.Path(sys.argv[2]).resolve() in p.parents, 'import outside checkout'"
        p=subprocess.run([python,'-c',code,pkg,str(checkout)],cwd=checkout,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120)
        log=target.parent/(target.name+'_source_import.log'); log.write_text(p.stdout or '')
        need(p.returncode==0,'Source import failed: '+str(log))
        return original_run(checkout,task_id,test,python,runner,target,timeout)
    original.run_test_on_checkout=checked_run
    results=[]
    for i,(r,m) in enumerate(zip(rows,plan),1):
        task=r['task_id']; current['repo']=r['repo']; target=out/'tasks'/task
        result={'task_id':task,'repo':r['repo'],'tc_success':m['tc_success'],'acr_success':None,'status':'UNRESOLVED','reason':m['reason'],'python':m['python'],'runner':m['runner'],'historical_evidence':m['evidence'],'buggy_classification':'','fixed_classification':''}
        print(f'[{i}/34] {task}',flush=True)
        try:
            if m['status']!='READY': raise RuntimeError(m['reason'])
            need(shutil.disk_usage(ACR).free>2*1024**3,'Less than 2 GiB free')
            stage=out/'staging'/task; stage.mkdir(parents=True)
            test=Path(r['acr_test_path']).read_bytes(); expected=LOCK[task]['test_sha256']; need(digest(test)==expected,'ACR test changed')
            (stage/'test_final.py').write_bytes(test)
            row={'task_id':task,'source_task_dir':m['source_task_dir'],'output_dir':str(stage),'status':'READY','test_sha256':expected}
            # Dry-run checks the exact metadata and runner without executing a TC test.
            dry=original.validate_one(row,target,m['python'],{},900,False,False)
            need(dry['base_commit']==r['base_commit'] and dry['official_patch_sha256']==LOCK[task]['patch_sha256'],'Original validator metadata mismatch')
            need(dry['runner']==m['runner'] and same_path(dry['python_executable'],m['python']),'Original validator selected a different runner/interpreter')
            target.parent.mkdir(parents=True,exist_ok=True)
            rec=original.validate_one(row,target,m['python'],{},900,True,r['repo'] in COMPILED)
            result['buggy_classification']=(rec.get('buggy') or {}).get('classification','')
            result['fixed_classification']=(rec.get('fixed') or {}).get('classification','')
            result['status'],result['acr_success'],result['reason']=classify(rec,target,expected)
        except Exception as e: result['reason']=str(e)
        results.append(result); dump(out/'task_results.json',results); write_csv(out/'paired_task_level_results.csv',results)
        print('  ',result['status'],result['reason'],flush=True)
    report=stats(results); dump(out/'statistical_summary.json',report); print(json.dumps(report,indent=2)); print('OUTPUT:',out,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--run',action='store_true',help='Replay frozen ACR tests only; compiled projects use historical editable source builds in existing dedicated envs'); ap.add_argument('--out',type=Path); args=ap.parse_args()
    rows=manifest(); plan=recover(rows)
    if args.run:
        out=(args.out or ACR/('acr_recovered34_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
        need(out.parent==ACR.resolve(),'Output must be a new direct child of auto-code-rover')
        replay(rows,plan,out)
    else: print('READ-ONLY PLAN: no tests, builds or environment changes performed.')
