import zipfile,json,csv,hashlib,collections,io,math,re, pathlib
import sys
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else 'execution_evidence.zip'); P='source_evidence/'; names=set(z.namelist())
def J(n):return json.loads(z.read(n))
def C(n):return list(csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig'))))
def H(b):return hashlib.sha256(b).hexdigest()
manifest=C('source_file_manifest.csv');assert all(H(z.read(P+r['source']))==r['sha256'] and len(z.read(P+r['source']))==int(r['bytes']) for r in manifest);assert len(manifest)==707
meta={r['task_id']:r for r in map(json.loads,z.read(P+'acr_missing9_git_recovery_ptyq44au/metadata_50.jsonl').decode().splitlines())}; gen={r['task_id']:r for r in map(json.loads,z.read(P+'generated_tests_real_project_50_acr.jsonl').decode().splitlines())}; hashes={r['task_id']:r for r in J('hash_verification.json')}; assert len(meta)==len(gen)==len(hashes)==50
for t,m in meta.items():
 b=z.read(P+'generated_tests_real_project_50_acr/real_project_50_same191/'+t+'/test_solution.py');assert b==gen[t]['test_code'].encode();assert H(b)==hashes[t]['test_sha256'];assert H(m['patch'].encode())==hashes[t]['patch_sha256'];assert m['base_commit']==hashes[t]['base_commit']
print('manifest and original files verified')
rows=C('acr_50_reported_status.csv');pairs=C('paired_43_reported_status.csv'); old={r['task_id']:r for r in J(P+'acr_consolidated50_jes2shxu/task_results.json')}
base='acr_final_targeted_retry_vvst0hx9'; mpl='acr_matplotlib_compiler_recovery_85mjb8u6/results'; ast='acr_astropy_final_validation_hhfcstmf/results'; native='acr_django13824_native_gexh111p'; fl='acr_flask4074_recovery_oii92rus'; reuse='acr_testcopilot_setup_reuse_camo4jwo'

def record_pair(t,path,mode):
 if mode=='normalized':
  b,f=[J(P+path+'/'+s+'/normalized_execution.json') for s in ['buggy','fixed']]
 elif mode=='targeted':
  b,f=[J(P+path+'/'+s+'_evidence/execution.json') for s in ['buggy','fixed']]
 else:raise ValueError(mode)
 assert b['test_sha256']==f['test_sha256']==hashes[t]['test_sha256'];assert b['python']==f['python'];assert b['returncode'] in (0,1) and f['returncode'] in (0,1)
 def normalize(d):
  ids=d['ids']; new={('test_acr_original'+k.split('test_acr_original',1)[1] if 'test_acr_original' in k else k):v for k,v in ids.items()};assert len(new)==len(ids);return new
 return normalize(b),normalize(f),b['python']
results=[];individual=[]
for r in rows:
 t=r['task_id'];st=r['acr_status'];h=hashes[t]; rr=dict(r,base_commit=h['base_commit'],patch_sha256=h['patch_sha256'],test_sha256=h['test_sha256'],evidence_path='',python='',buggy_count='',fixed_count='',buggy_failures='',fixed_failures='',skipped='',source_status='');
 if st in ('COMPLETED_NO_STRICT_REGRESSION','PARTIAL_EXECUTION'):
  if t=='matplotlib__matplotlib-25334':
   assert (h['base_commit'],h['patch_sha256'],h['test_sha256'])==('07c43e4a87130880b5a01eca16de492bb800c26e','d1647d1b1aa61bebd94e92a09f78788a049d5fc6eba49d1d583b28e8600787e8','f0ae878471c0e6c2c31f1eee105fb1537ea6ea61f50cb58351c19ca5a6ec4747');rr.update(evidence_path='../../baseline_comparison/paired_execution_evidence.zip::tasks/'+t+'/',source_status='Previously verified GitHub paired archive; new recovery build failed; retained historical pass/pass',python='testcopilot_all39/bin/python3.9',buggy_count=7,fixed_count=7,buggy_failures=0,fixed_failures=0,skipped=0);results.append(rr);continue
  if t=='django__django-13824':
   path=native; b,f=[J(P+path+'/'+s+'_results.json') for s in ['buggy','fixed']];s=J(P+path+'/summary.json');assert s['test_sha256']==h['test_sha256'] and s['base_commit']==h['base_commit'];py=s['python']
  else:
   if t=='astropy__astropy-14702':path=ast+'/tasks/'+t;mode='normalized'
   elif t in ['matplotlib__matplotlib-13908','matplotlib__matplotlib-13980']:path=mpl+'/tasks/'+t;mode='normalized'
   elif t=='django__django-12796':path=reuse+'/'+t;mode='targeted'
   elif t=='pallets__flask-4074':path=fl+'/'+t;mode='targeted'
   elif old[t]['status']=='NO_STRICT_REGRESSION':path=old[t]['evidence_source']+'/tasks/'+t;mode='normalized'
   else:path=base+'/'+t;mode='targeted'
   b,f,py=record_pair(t,path,mode)
  assert b and set(b)==set(f),(t,b,f)
  assert set(b.values())|set(f.values()) <= {'pass','failure','skipped'},(t,b,f)
  cand=[i for i in b if b[i]=='failure' and f[i]=='pass'];skip=sum(b[i]=='skipped' or f[i]=='skipped' for i in b)
  assert len(cand)==int(r['individual_fail_to_pass_candidates']),(t,len(cand),r)
  assert (skip>0)==(st=='PARTIAL_EXECUTION'),(t,skip)
  assert not (cand and all(v=='pass' for v in f.values()))
  rr.update(evidence_path=P+path,python=py,buggy_count=len(b),fixed_count=len(f),buggy_failures=sum(v=='failure' for v in b.values()),fixed_failures=sum(v=='failure' for v in f.values()),skipped=skip,source_status='Archived paired test outcomes inspected')
  for i in b:individual.append({'task_id':t,'test_id':i,'buggy':b[i],'fixed':f[i],'fail_to_pass':i in cand,'evidence_path':P+path})
 elif st=='INVALID_GENERATED_SUITE':
  code=gen[t]['test_code'];assert any(s in code for s in ['your_actual_repository','from myapp.models','from your_app.models']);rr.update(evidence_path=P+'acr_missing9_validation_hp8p3_qq/results/tasks/'+t,source_status='Placeholder or unrelated imports confirmed in original generated file and collection logs')
 else:
  rr.update(evidence_path=P+('acr_missing9_validation_hp8p3_qq/results/tasks/'+t if t.startswith(('pyvista','sqlfluff')) else old[t]['evidence_source']+'/tasks/'+t),source_status='Unresolved; not imputed as a failure')
 rr['evidence_level']=rr['source_status'];results.append(rr)
print(collections.Counter(r['acr_status'] for r in results));print('individual',len(individual),'fail_to_pass',sum(r['fail_to_pass'] for r in individual)); print('completed',[(r['task_id'],r['buggy_failures'],r['fixed_failures']) for r in results if r['acr_status']=='COMPLETED_NO_STRICT_REGRESSION']);print('pairs',collections.Counter(r['pair_outcome'] if 'pair_outcome' in r else str(r)[:10] for r in pairs)); print(pairs[0]);
pathlib.Path('verified_acr.json').write_text(json.dumps({'results':results,'individual':individual,'pairs':pairs},indent=2))
