#!/usr/bin/env python3
"""Version 3: implementation-aware reference mapping and mutation audit. Does NOT reconstruct historical executions.
Run only in an isolated environment: generated tests execute arbitrary Python.
Dependencies: pandas, openpyxl, pytest (+ benchmark-specific dependencies).
"""
import argparse, ast, copy, csv, gzip, hashlib, json, os, re, subprocess, sys, tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

DATASETS=('HumanEval','MBPP','LeetCode')
DEFAULTS={'HumanEval':('HumanEvalu_Scanerio_testcases.xlsx','Testcases'),
          'MBPP':('mbpp_Scanerio_testcases.xlsx','Testcases '),
          'LeetCode':('agent_per_row_scenarios.csv','Fixed_Testcases')}
PRELUDE='from typing import *\nimport math, itertools, collections, functools, heapq, bisect, operator, re, string\n'
TEXT_OPS=[(' == ',' != '),(' != ',' == '),(' <= ',' < '),(' >= ',' > '),(' < ',' <= '),(' > ',' >= '),(' + ',' - '),(' - ',' + '),(' and ',' or '),(' or ',' and '),(' True',' False'),(' False',' True')]

def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def clean(s):
    s=str(s or '').strip('\n')
    b=re.findall(r'```(?:python|py)?\s*\n(.*?)```',s,flags=re.S|re.I)
    return '\n\n'.join(b) if b else s

def norm(s): return re.sub(r'[^a-z0-9]','',str(s).lower())
def get(r,*keys):
    d={norm(k):v for k,v in r.items()}
    for k in keys:
        v=d.get(norm(k),'')
        if v is not None and not isinstance(v,(dict,list)) and str(v).strip() not in ('','nan','None','N/A'):
            return str(v)
    return ''
def read(path):
    p=Path(path)
    if p.name.endswith('.jsonl.gz'):
        with gzip.open(p,'rt',encoding='utf-8') as f:return [json.loads(x) for x in f if x.strip()]
    if p.suffix=='.jsonl': return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    if p.suffix=='.json':
        x=json.loads(p.read_text()); return x if isinstance(x,list) else x.get('data',x.get('problems',[]))
    return (pd.read_excel(p,dtype=str,keep_default_na=False) if p.suffix in ('.xlsx','.xls') else pd.read_csv(p,dtype=str,keep_default_na=False)).to_dict('records')
def target(r):
    name=get(r,'entry_point','Method_Inferred','target_method','function_name','func_name','method_name')
    if name: return name
    text=get(r,'Functional Requirement','prompt','requirement')
    m=re.search(r'(?:Method\s+Signature|Signature)\s*:\s*def\s+(\w+)\s*\(',text,re.I)
    return m.group(1) if m else ''
def rawid(r): return get(r,'Dataset_ID','task_id','task_num','problem_id','id')
def names(code):
    try: return [n.name for n in ast.parse(code).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
    except SyntaxError: return []
def reference_code(r):
    canonical=get(r,'canonical_solution')
    if canonical: return get(r,'prompt')+canonical
    return clean(get(r,'Code','reference_code','correct_code','fixed_code','solution_code','python_solution','solution'))
def reference_index(path):
    index=defaultdict(list); byid=defaultdict(list)
    for i,r in enumerate(read(path),1):
        c=reference_code(r); n=target(r); rid=rawid(r) or f'refrow:{i}'
        if not c.strip(): continue
        rec=(rid,c)
        byid[rid].append(rec)
        for k in set([n] if n else names(c)): index[k].append(rec)
    return index,byid


def top_level_functions(code):
    try:
        tree=ast.parse(clean(code))
    except Exception:
        return []
    return [n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]

def function_signature(node):
    a=node.args
    args=[x.arg for x in (a.posonlyargs+a.args)]
    if a.vararg: args.append('*'+a.vararg.arg)
    args += [x.arg for x in a.kwonlyargs]
    if a.kwarg: args.append('**'+a.kwarg.arg)
    return tuple(x for x in args if x not in ('self','cls'))

def function_fingerprint(code,name):
    try: tree=ast.parse(clean(code))
    except Exception: return ''
    for node in tree.body:
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name==name:
            node=copy.deepcopy(node)
            if node.body and isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):
                node.body=node.body[1:]
            node.returns=None
            for arg in node.args.posonlyargs+node.args.args+node.args.kwonlyargs:
                arg.annotation=None
            if node.args.vararg: node.args.vararg.annotation=None
            if node.args.kwarg: node.args.kwarg.annotation=None
            return ast.dump(node,include_attributes=False)
    return ''

def requirement_target(row):
    text=get(row,'functional requirement','Functional Requirement','prompt','requirement')
    m=re.search(r'(?:Method\s+Signature|Signature)\s*:\s*def\s+(\w+)\s*\(',text,re.I)
    if not m:
        m=re.search(r'\bdef\s+(\w+)\s*\(',text)
    return m.group(1) if m else ''

def called_function_names(test_source):
    try: tree=ast.parse(clean(test_source))
    except Exception: return []
    calls=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Call):
            f=node.func
            if isinstance(f,ast.Name): calls.append(f.id)
            elif isinstance(f,ast.Attribute): calls.append(f.attr)
    return list(dict.fromkeys(calls))

def solution_class_methods(code):
    try: tree=ast.parse(clean(code))
    except Exception: return []
    for node in tree.body:
        if isinstance(node,ast.ClassDef) and node.name=='Solution':
            return [x.name for x in node.body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef)) and not x.name.startswith('_')]
    return []

def leetcode_called_methods(test_source):
    try: tree=ast.parse(clean(test_source))
    except Exception: return []
    solvars=set()
    for node in ast.walk(tree):
        if isinstance(node,(ast.Assign,ast.AnnAssign)):
            value=node.value
            if isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id=='Solution':
                targets=node.targets if isinstance(node,ast.Assign) else [node.target]
                for t in targets:
                    if isinstance(t,ast.Name): solvars.add(t.id)
    methods=[]
    for node in ast.walk(tree):
        if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute): continue
        value=node.func.value
        if (isinstance(value,ast.Name) and value.id in solvars) or (
            isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id=='Solution'
        ):
            if not node.func.attr.startswith('__'):
                methods.append(node.func.attr)
    return list(dict.fromkeys(methods))

def token_similarity(a,b):
    def toks(x):
        return {w.lower() for w in re.findall(r'[A-Za-z]{3,}',str(x)) if w.lower() not in {'the','and','for','with','that','this','given','return','write','function'}}
    x,y=toks(a),toks(b)
    return len(x&y)/len(x|y) if x and y else 0.0

def resolve_python_reference(row, source_code, tests, ref_records, explicit_ref=''):
    """Resolve HE/MBPP from source implementation first; never choose a duplicate name arbitrarily."""
    req_name=requirement_target(row)
    source_defs=top_level_functions(source_code)
    source_names=[x.name for x in source_defs]
    test_calls=set(called_function_names(tests))
    called_defs=[n for n in source_names if n in test_calls]
    if req_name in source_names:
        target_name=req_name
    elif len(called_defs)==1:
        target_name=called_defs[0]
    elif len(source_names)==1:
        target_name=source_names[0]
    elif len(called_defs)>1:
        target_name=''
    else:
        target_name=''
    if not target_name:
        return '', '', '', 'AMBIGUOUS_TARGET', 'Could not uniquely identify the task function from requirement, source, and tests.'
    if explicit_ref:
        candidates=[r for r in ref_records if str(r.get('task_num',''))==str(explicit_ref) or str(r.get('task_title',''))==str(explicit_ref)]
    else:
        candidates=[r for r in ref_records if str(r.get('func_name',''))==target_name]
    if not candidates:
        return target_name,'','','REFERENCE_MISSING',f'No reference candidate for function {target_name}.'
    src_fp=function_fingerprint(source_code,target_name)
    exact=[]
    for r in candidates:
        refcode=str(r.get('python_solution','') or '')
        if function_fingerprint(refcode,target_name) and function_fingerprint(refcode,target_name)==src_fp:
            exact.append(r)
    if len(exact)==1:
        r=exact[0]
        return target_name,str(r.get('task_num','')),str(r.get('python_solution','')),'MAPPED','Exact normalized function-AST match.'
    if len(exact)>1:
        candidates=exact
    else:
        src_node=next((x for x in source_defs if x.name==target_name),None)
        if src_node:
            sig=function_signature(src_node)
            same_sig=[]
            for r in candidates:
                ref_nodes=top_level_functions(str(r.get('python_solution','') or ''))
                if any(x.name==target_name and function_signature(x)==sig for x in ref_nodes):
                    same_sig.append(r)
            if len(same_sig)==1:
                r=same_sig[0]
                return target_name,str(r.get('task_num','')),str(r.get('python_solution','')),'MAPPED_SIGNATURE','Unique function name and signature; implementation AST differs.'
            if same_sig: candidates=same_sig
    if len(candidates)==1:
        r=candidates[0]
        return target_name,str(r.get('task_num','')),str(r.get('python_solution','')),'MAPPED_NAME_ONLY','Unique function-name candidate; implementation requires review.'
    scored=sorted(((token_similarity(get(row,'functional requirement','Functional Requirement','prompt'),r.get('description','')),r) for r in candidates),key=lambda x:x[0],reverse=True)
    if scored and scored[0][0]>=0.20 and (len(scored)==1 or scored[0][0]-scored[1][0]>=0.08):
        r=scored[0][1]
        return target_name,str(r.get('task_num','')),str(r.get('python_solution','')),'MAPPED_DESCRIPTION','Unique description-supported candidate; implementation requires review.'
    ids=[str(r.get('task_num','')) for r in candidates]
    return target_name,'','','AMBIGUOUS_REFERENCE','Candidates remain ambiguous: '+','.join(ids)

def resolve_leetcode(row, source_code, tests):
    methods=solution_class_methods(source_code)
    calls=leetcode_called_methods(tests)
    hint=get(row,'Method_Inferred')
    if len(calls)==1:
        target_name=calls[0]
        method_source='test-suite call'
    elif len(calls)>1:
        # Use the hint only if it is a real public method and appears among calls.
        if hint in calls and hint in methods:
            target_name=hint; method_source='Method_Inferred disambiguated test calls'
        else:
            return '', 'AMBIGUOUS_TARGET', f'Multiple Solution methods called by tests: {calls}'
    elif hint and hint!='__init__' and hint in methods:
        target_name=hint; method_source='Method_Inferred fallback'
    elif len(methods)==1:
        target_name=methods[0]; method_source='single public Solution method'
    else:
        return '', 'AMBIGUOUS_TARGET', f'Could not identify target method; methods={methods}, calls={calls}, hint={hint}'
    if target_name not in methods:
        return target_name,'DATA_MISMATCH',f'Test suite calls {target_name}, but it is not a public method of Solution.'
    return target_name,'MAPPED',f'Matched LeetCode Dataset_ID={rawid(row)}; target from {method_source}.'

def write_csv(path,rows,fields=None):
    rows=list(rows)
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader();w.writerows(rows)

def jsonwrite(path,obj): Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')


def executable_ast_dump(tree):
    tree=copy.deepcopy(tree)
    def strip(node):
        if hasattr(node,'body') and isinstance(node.body,list) and node.body:
            first=node.body[0]
            if isinstance(first,ast.Expr) and isinstance(first.value,ast.Constant) and isinstance(first.value.value,str):
                node.body=node.body[1:]
        for child in ast.iter_child_nodes(node):
            strip(child)
    strip(tree)
    return ast.dump(tree,include_attributes=False)

class SingleMutationTransformer(ast.NodeTransformer):
    # Same operator order and traversal as supplied compute_all_metrics_with_mutation.py.
    def __init__(self,idx): self.idx=idx;self.current=0;self.changed=False;self.description='';self.location=''
    def choose(self,description,node):
        if self.current==self.idx and not self.changed:
            self.changed=True;self.description=description;self.location=f'{getattr(node,"lineno",0)}:{getattr(node,"col_offset",0)}';return True
        self.current+=1;return False
    def replace(self,node,attr,mapping,kind):
        self.generic_visit(node);op=getattr(node,attr)
        if type(op) in mapping and self.choose(f'{kind} {type(op).__name__}->{mapping[type(op)].__name__}',node): setattr(node,attr,mapping[type(op)]())
        return node
    def visit_Compare(self,node):
        self.generic_visit(node)
        mp={ast.Eq:ast.NotEq,ast.NotEq:ast.Eq,ast.Lt:ast.LtE,ast.LtE:ast.Lt,ast.Gt:ast.GtE,ast.GtE:ast.Gt,ast.Is:ast.IsNot,ast.IsNot:ast.Is,ast.In:ast.NotIn,ast.NotIn:ast.In}
        if len(node.ops)==1 and type(node.ops[0]) in mp:
            old=type(node.ops[0]);new=mp[old]
            if self.choose(f'Compare {old.__name__}->{new.__name__}',node):node.ops[0]=new()
        return node
    def visit_BinOp(self,n): return self.replace(n,'op',{ast.Add:ast.Sub,ast.Sub:ast.Add,ast.Mult:ast.FloorDiv,ast.FloorDiv:ast.Mult,ast.Div:ast.Mult,ast.Mod:ast.Add},'BinOp')
    def visit_BoolOp(self,n): return self.replace(n,'op',{ast.And:ast.Or,ast.Or:ast.And},'BoolOp')
    def visit_UnaryOp(self,n):
        self.generic_visit(n)
        return n.operand if isinstance(n.op,ast.Not) and self.choose('UnaryOp remove Not',n) else n
    def visit_Constant(self,n):
        v=n.value
        if isinstance(v,bool): new=not v;kind='bool'
        elif isinstance(v,int):new=1 if v==0 else 0 if v==1 else v+1;kind='int'
        elif isinstance(v,float):new=v+1.0;kind='float'
        else:return n
        return ast.copy_location(ast.Constant(value=new),n) if self.choose('Constant '+kind,n) else n

def candidates(code,dataset,cap):
    """Returns all attempted variants up to retained cap; invalid and duplicates are logged."""
    original=ast.parse(code); original_ast=executable_ast_dump(original)
    seen=set();rows=[];retained=0
    def accept(c,op,site):
        nonlocal retained
        status='RETAINED';why='';identical=False
        try:
            t=ast.parse(c);compile(c,'solution.py','exec');identical=executable_ast_dump(t)==original_ast
        except Exception as e:status='INVALID';why=str(e)
        if status=='RETAINED' and identical:status='DUPLICATE';why='mutation did not change executable AST (e.g., comment/docstring-only change)'
        if status=='RETAINED' and (c in seen or c==code):status='DUPLICATE';why='duplicate source or unchanged text'
        if status=='RETAINED':seen.add(c);retained+=1
        rows.append(dict(operator=op,site=site,generation_status=status,generation_reason=why,ast_identical=identical,code=c))
    if dataset=='LeetCode':
        for old,new in TEXT_OPS:
            start=0
            while retained<cap:
                i=code.find(old,start)
                if i<0:break
                accept(code[:i]+new+code[i+len(old):],old.strip()+' -> '+new.strip(),str(i));start=i+len(old)
            if retained>=cap:break
    else:
        idx=0
        while retained<cap:
            t=SingleMutationTransformer(idx);tree=t.visit(copy.deepcopy(original));ast.fix_missing_locations(tree)
            if not t.changed:break
            try:c=ast.unparse(tree)
            except Exception as e:
                rows.append(dict(operator=t.description,site=t.location,generation_status='INVALID',generation_reason=str(e),ast_identical=False,code=''));idx+=1;continue
            accept(c,t.description,t.location);idx+=1
    return rows

# The plugin records actual calls to the intended function in the local solution.py.
# Collection/setup failures are never counted as kills. No target alias guessing.
PLUGIN=r'''
import json, os, sys, pytest
from pathlib import Path
records=[]
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    hit=[False];prev=sys.getprofile();target=os.environ['AUDIT_TARGET'];solution=Path('solution.py').resolve()
    def trace(frame,event,arg):
        if event=='call' and frame.f_code.co_name==target and Path(frame.f_code.co_filename).resolve()==solution:hit[0]=True
    sys.setprofile(trace)
    try:yield
    finally:sys.setprofile(prev);item._audit_hit=hit[0]
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item,call):
    out=yield;rep=out.get_result()
    records.append({'id':rep.nodeid,'phase':rep.when,'outcome':rep.outcome,'target_called':getattr(item,'_audit_hit',False), 'xfail':hasattr(rep,'wasxfail'),'detail':str(rep.longrepr)[:2000] if rep.failed else ''})
def pytest_sessionfinish(session,exitstatus):
    Path('audit_results.json').write_text(json.dumps(records))
'''

def prepare_test(source,n,ds):
    s=clean(source)
    if not s.strip():raise ValueError('missing test suite')
    t=ast.parse(s);removed=[];body=[]
    for node in t.body:
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) and (node.name==n or (ds=='LeetCode' and node.name=='Solution')):
            removed.append(node.name);continue
        # A top-level direct call to a test driver is moved under pytest, not run at import.
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and (node.value.func.id.startswith('test_') or node.value.func.id in ('run_tests','main','check')):
            removed.append('top-level driver call:'+node.value.func.id);continue
        body.append(node)
    t.body=body
    # Keep __future__ imports first; import the real target explicitly.
    pos=0
    if body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant) and isinstance(body[0].value.value,str):pos=1
    while pos<len(body) and isinstance(body[pos],ast.ImportFrom) and body[pos].module=='__future__':pos+=1
    importcode='from solution import *\n'+('from solution import Solution\n' if ds=='LeetCode' else f'from solution import {n}\n')
    t.body[pos:pos]=ast.parse(importcode).body
    # Standalone generated run_tests/check functions are often not collected by pytest.
    functions={x.name:x for x in body if isinstance(x,ast.FunctionDef)}
    if not any(k.startswith('test_') for k in functions) and not any(isinstance(x,ast.ClassDef) and x.name.startswith('Test') for x in body):
        if 'run_tests' in functions and not functions['run_tests'].args.args:
            t.body.extend(ast.parse('def test_audit_driver():\n    run_tests()').body);removed.append('wrapped run_tests')
        elif 'check' in functions and len(functions['check'].args.args)==1 and ds!='LeetCode':
            t.body.extend(ast.parse(f'def test_audit_driver():\n    check({n})').body);removed.append('wrapped check(candidate)')
        elif 'main' in functions and not functions['main'].args.args:
            t.body.extend(ast.parse('def test_audit_driver():\n    main()').body);removed.append('wrapped main')
    ast.fix_missing_locations(t);result=ast.unparse(t)+'\n';compile(result,'test_generated.py','exec')
    return result,'; '.join(removed)

def run(code,test,target_name,timeout):
    with tempfile.TemporaryDirectory(prefix='mutation_audit_') as d:
        p=Path(d);(p/'solution.py').write_text(code);(p/'test_generated.py').write_text(test);(p/'audit_plugin.py').write_text(PLUGIN)
        env=os.environ.copy();env.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',AUDIT_TARGET=target_name,PYTHONPATH=d)
        try:
            q=subprocess.run([sys.executable,'-m','pytest','-q','-p','audit_plugin','test_generated.py'],cwd=d,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout)
        except subprocess.TimeoutExpired:return {'rc':124,'records':[],'output':'TIMEOUT'}
        except Exception as e:return {'rc':125,'records':[],'output':str(e)}
        try: records=json.loads((p/'audit_results.json').read_text())
        except Exception:records=[]
        return {'rc':q.returncode,'records':records,'output':q.stdout[-3000:]}

def reference_ok(r):
    calls=[x for x in r['records'] if x['phase']=='call']
    return r['rc']==0 and bool(calls) and all(x['outcome']=='passed' and not x['xfail'] for x in r['records']) and any(x['target_called'] for x in calls)
def classify(ref,mut):
    if mut['rc']==124:return 'INCONCLUSIVE_TIMEOUT'
    if mut['rc'] not in (0,1):return 'INCONCLUSIVE_HARNESS'
    a={x['id']:x for x in ref['records'] if x['phase']=='call'};b={x['id']:x for x in mut['records'] if x['phase']=='call'}
    # A failed call that actually executed the mutated target is a kill, even if another test is inconclusive.
    if any(k in a and a[k]['outcome']=='passed' and a[k]['target_called'] and x['outcome']=='failed' and x['target_called'] and not x['xfail'] for k,x in b.items()):return 'KILLED'
    if mut['rc']==0 and set(a)==set(b) and all(x['outcome']=='passed' and not x['xfail'] for x in mut['records']) and all(not x['target_called'] or b[k]['target_called'] for k,x in a.items()):return 'SURVIVED'
    return 'INCONCLUSIVE_EXECUTION'


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--human',default=DEFAULTS['HumanEval'][0]);ap.add_argument('--mbpp',default=DEFAULTS['MBPP'][0]);ap.add_argument('--leetcode',default=DEFAULTS['LeetCode'][0])
    ap.add_argument('--human-reference',required=True,help='Original official HumanEval JSONL (prompt + canonical_solution), or table with reference code and IDs')
    ap.add_argument('--mbpp-reference',required=True,help='Original official MBPP JSON/JSONL or table with code and task IDs')
    ap.add_argument('--row-map',help='Optional CSV: dataset,row,reference_id,target. row is 1-based data row. Explicitly resolve ambiguous or missing signatures.')
    ap.add_argument('--baseline',action='append',nargs=4,metavar=('METHOD','DATASET','FILE','TEST_COLUMN'),default=[],help='Repeat for every baseline and dataset. Baseline rows need matching IDs or unique signatures.')
    ap.add_argument('--expected-methods',nargs='+',default=['TestCopilot'],help='List every method included in the paper mutation comparison, including TestCopilot.')
    ap.add_argument('--human-tests',default='Testcases');ap.add_argument('--mbpp-tests',default='Testcases ');ap.add_argument('--leetcode-tests',default='Fixed_Testcases')
    ap.add_argument('--ast-cap',type=int,default=15);ap.add_argument('--leetcode-cap',type=int,default=40)
    ap.add_argument('--timeout',type=int,default=30);ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--limit',type=int,help='Smoke test only: first N rows per dataset')
    ap.add_argument('--out',default='mutation_audit_output');ap.add_argument('--manifest-only',action='store_true',help='Generate manifest and mapping, no execution or MS')
    args=ap.parse_args()
    if min(args.ast_cap,args.leetcode_cap,args.timeout,args.jobs)<1 or (args.limit is not None and args.limit<1):ap.error('caps, timeout, jobs and limit must be positive')
    files={'HumanEval':(args.human,args.human_tests),'MBPP':(args.mbpp,args.mbpp_tests),'LeetCode':(args.leetcode,args.leetcode_tests)}
    required_paths=[args.human,args.mbpp,args.leetcode,args.human_reference,args.mbpp_reference]
    if args.row_map: required_paths.append(args.row_map)
    required_paths.extend(x[2] for x in args.baseline)
    missing=[str(p) for p in required_paths if not Path(p).is_file()]
    if missing: ap.error('input file(s) not found: '+', '.join(missing)+'; use absolute paths or copy the files into the working directory')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):ap.error('output directory must be empty; choose a fresh --out')
    refs={'HumanEval':reference_index(args.human_reference),'MBPP':reference_index(args.mbpp_reference)}
    rowmap={}
    if args.row_map:
        for r in read(args.row_map):
            k=(get(r,'dataset'),int(get(r,'row')))
            if k in rowmap:ap.error('duplicate row-map key '+str(k))
            rowmap[k]=r
    methods=list(dict.fromkeys(['TestCopilot']+args.expected_methods+[x[0] for x in args.baseline]));baseline={};inputs=[args.human,args.mbpp,args.leetcode,args.human_reference,args.mbpp_reference]
    if args.row_map:inputs.append(args.row_map)
    for method,ds,path,col in args.baseline:
        if ds not in DATASETS or method=='TestCopilot' or (method,ds) in baseline:ap.error('invalid or duplicate baseline: '+str((method,ds)))
        rows=read(path);ids=defaultdict(list);sig=defaultdict(list)
        for r in rows:
            if rawid(r):ids[rawid(r)].append(r)
            if target(r):sig[target(r)].append(r)
        baseline[method,ds]=(ids,sig,col);inputs.append(path)
    missing_baselines=[f'{m}/{ds}' for m in methods if m!='TestCopilot' for ds in DATASETS if (m,ds) not in baseline]
    if missing_baselines and not args.manifest_only:ap.error('missing baseline files: '+', '.join(missing_baselines))
    jsonwrite(out/'run_config.json',{'args':vars(args),'methods':methods,'input_sha256':{str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in inputs},'python':sys.version,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'manual_equivalence_assessed':False,'manual_exclusions':0,'historical_reproduction':False})
    tasks=[];manifest=[];mapping=[]
    ref_records={'HumanEval':read(args.human_reference),'MBPP':read(args.mbpp_reference)}
    for ds,(path,col) in files.items():
        rows=read(path);freq=Counter(target(r) for r in rows);idfreq=Counter(rawid(r) for r in rows if rawid(r))
        for i,r in enumerate(rows[:args.limit],1):
            tid=f'{ds}:row:{i}'
            suite=get(r,col)
            if ds in ('HumanEval','MBPP'):
                code=clean(get(r,'Code','code','reference_code','correct_code','solution_code'))
                if not code:
                    # Only use canonical reference as source when the input explicitly has no Code column/value.
                    code=''
                rm=rowmap.get((ds,i),{})
                n,refid,canonical,status,reason=resolve_python_reference(r,code,suite,ref_records[ds],get(rm,'reference_id'))
                if status in ('MAPPED','MAPPED_SIGNATURE','MAPPED_NAME_ONLY','MAPPED_DESCRIPTION'):
                    if not code: code=canonical
                reqname=requirement_target(r)
                consistency='CONSISTENT'
                if status in ('MAPPED_SIGNATURE','MAPPED_NAME_ONLY','MAPPED_DESCRIPTION'):
                    consistency='REVIEW'
                if reqname and n and reqname!=n:
                    consistency='DATA_MISMATCH'
                    reason=(reason+' ' if reason else '')+f'Requirement signature names {reqname}, but source/test target is {n}.'
                if not code.strip():
                    status='REFERENCE_MISSING';reason='No source Code column/value and no unambiguous canonical reference.'
            else:
                code=clean(get(r,'Code','Correct_Code','Correct Code','reference_code'))
                # Target inference uses the Fixed_Testcases first; fallback columns are used only to infer target.
                target_test=suite
                if not leetcode_called_methods(target_test):
                    for alt in ('Testcases_After_MethodFix','Testcases_Original'):
                        alt_test=get(r,alt)
                        if leetcode_called_methods(alt_test):
                            target_test=alt_test
                            break
                n,status,reason=resolve_leetcode(r,code,target_test)
                refid=f'LeetCode-{rawid(r)}'
                canonical=code
                consistency='CONSISTENT' if status=='MAPPED' else 'REVIEW'
                if not code.strip():
                    status='REFERENCE_MISSING';reason='Missing Code implementation.'
            try:
                if code: compile(code,'solution.py','exec')
            except Exception as e:
                status='REFERENCE_INVALID';reason=f'Implementation syntax/compile error: {e}'
            tests_calls=leetcode_called_methods(suite) if ds=='LeetCode' else called_function_names(suite)
            test_target_present=(n in tests_calls) if n else False
            if status.startswith('MAPPED') and not test_target_present:
                consistency='REVIEW'
                reason=(reason+' ' if reason else '')+'Selected test column does not visibly call the mapped target; reference execution must decide eligibility.'
            source_hash=digest(code) if code else ''
            mapping.append(dict(dataset=ds,task_id=tid,input_row=i,input_id=rawid(r),target=n,reference_id=refid,
                reference_match=reason,reference_sha256=digest(canonical) if canonical else '',source_sha256=source_hash,
                status=status,consistency_status=consistency,test_target_present=test_target_present,
                duplicate_input_signature=freq[target(r)]>1 if target(r) else False,
                duplicate_input_id=bool(rawid(r) and idfreq[rawid(r)]>1),reason=reason))
            if not status.startswith('MAPPED') or consistency=='DATA_MISMATCH' or not code.strip():
                continue
            suites={'TestCopilot':suite}
            for m in methods:
                if m=='TestCopilot':continue
                if (m,ds) not in baseline:suites[m]='';continue
                ids,sig,bcol=baseline[m,ds]
                found=ids.get(rawid(r),[]) if rawid(r) and idfreq[rawid(r)]==1 else []
                if not found and refid:found=ids.get(refid,[])
                if not found and n and freq[n]==1:found=sig.get(n,[])
                suites[m]=get(found[0],bcol) if len(found)==1 else ''
            task=dict(dataset=ds,task_id=tid,target=n,reference=code,suites=suites,reference_id=refid)
            task['candidates']=candidates(code,ds,args.leetcode_cap if ds=='LeetCode' else args.ast_cap)
            for j,c in enumerate(task['candidates'],1):
                c.update(dataset=ds,task_id=tid,reference_id=refid,mutant_id=f'{tid}:C{j}',reference_sha256=source_hash,mutant_sha256=digest(c['code']),equivalence_status='NOT_ASSESSED',manually_excluded=0)
                manifest.append(c)
            tasks.append(task)
    write_csv(out/'reference_mapping.csv',mapping)
    write_csv(out/'mutant_manifest.csv',[{k:v for k,v in c.items() if k!='code'} for c in manifest])
    with (out/'mutant_sources.jsonl').open('w') as f:
        for c in manifest:f.write(json.dumps(c,ensure_ascii=False)+'\n')
    with (out/'reference_sources.jsonl').open('w') as f:
        for t in tasks:f.write(json.dumps({k:t[k] for k in ('dataset','task_id','reference_id','target','reference')},ensure_ascii=False)+'\n')
    status_counts=Counter(x['status'] for x in mapping)
    consistency_counts=Counter(x['consistency_status'] for x in mapping)
    mapping_summary=[]
    for ds in DATASETS:
        subset=[x for x in mapping if x['dataset']==ds]
        mapping_summary.append(dict(
            dataset=ds,total_rows=len(subset),
            mapped=sum(str(x['status']).startswith('MAPPED') for x in subset),
            ambiguous=sum(x['status']=='AMBIGUOUS_REFERENCE' or x['status']=='AMBIGUOUS_TARGET' for x in subset),
            reference_missing=sum(x['status']=='REFERENCE_MISSING' for x in subset),
            reference_invalid=sum(x['status']=='REFERENCE_INVALID' for x in subset),
            data_mismatch=sum(x['consistency_status']=='DATA_MISMATCH' or x['status']=='DATA_MISMATCH' for x in subset),
            review=sum(x['consistency_status']=='REVIEW' for x in subset),
            audit_tasks=sum(t['dataset']==ds for t in tasks),
            generated_candidates=sum(c['dataset']==ds for c in manifest),
            retained_candidates=sum(c['dataset']==ds and c['generation_status']=='RETAINED' for c in manifest)
        ))
    write_csv(out/'mapping_summary.csv',mapping_summary)
    jsonwrite(out/'audit_status.json',{
        'stage':'MAPPING_AND_MANIFEST_ONLY' if args.manifest_only else 'MAPPING_AND_MANIFEST',
        'scope':'NEW_AUDIT_ONLY','input_rows':len(mapping),'audit_tasks':len(tasks),
        'mapped_rows':sum(str(x['status']).startswith('MAPPED') for x in mapping),
        'ambiguous_rows':status_counts['AMBIGUOUS_REFERENCE']+status_counts['AMBIGUOUS_TARGET'],
        'reference_missing_rows':status_counts['REFERENCE_MISSING'],
        'reference_invalid_rows':status_counts['REFERENCE_INVALID'],
        'data_mismatch_rows':sum(x['consistency_status']=='DATA_MISMATCH' or x['status']=='DATA_MISMATCH' for x in mapping),
        'review_rows':consistency_counts['REVIEW'],
        'status_counts':dict(status_counts),'consistency_counts':dict(consistency_counts),
        'manual_equivalence_assessment':'NOT_PERFORMED','manually_excluded_equivalents':0,
        'historical_scores_verified':False,
        'warning':'Mapping/manifest results are from a new audit. Review DATA_MISMATCH and REVIEW rows; no historical execution is reconstructed.'
    })
    print(f'Rows={len(mapping)} | reference-mapped={sum(str(x["status"]).startswith("MAPPED") for x in mapping)} | audit-eligible-for-next-stage={len(tasks)} | data-mismatch={sum(x["consistency_status"]=="DATA_MISMATCH" for x in mapping)} | unresolved={sum(not str(x["status"]).startswith("MAPPED") for x in mapping)}',flush=True)
    print(f'Mutant candidates={len(manifest)} | retained={sum(c["generation_status"]=="RETAINED" for c in manifest)}',flush=True)
    print('Mapping summary:',dict(status_counts),dict(consistency_counts),flush=True)
    if args.manifest_only:return
    validation=[];executions=[];exec_path=out/'execution_records.jsonl';val_path=out/'reference_runs.jsonl'
    with ThreadPoolExecutor(max_workers=args.jobs) as pool,exec_path.open('w') as ef,val_path.open('w') as vf:
        for i,t in enumerate(tasks,1):
            ds,tid,n=t['dataset'],t['task_id'],t['target'];prepared={};reference_runs={};eligible=True
            for m in methods:
                why='';changes='';rr=None;test=''
                try:
                    test,changes=prepare_test(t['suites'][m],n,ds)
                    rr=run(t['reference'],test,n,args.timeout)
                    if not reference_ok(rr):why='reference suite did not pass cleanly with target execution'
                except Exception as e:why=str(e)
                ok=not why;eligible=eligible and ok
                if ok:prepared[m]=test;reference_runs[m]=rr
                v=dict(dataset=ds,task_id=tid,method=m,status='PASS' if ok else 'INELIGIBLE',reason=why,normalization=changes,test_sha256=digest(test) if test else '',original_test_sha256=digest(t['suites'][m]),returncode=rr['rc'] if rr else '')
                validation.append(v);vf.write(json.dumps({**v,'run':rr,'prepared_test':test},ensure_ascii=False)+'\n');vf.flush()
            retained=[c for c in t['candidates'] if c['generation_status']=='RETAINED']
            def job(pair):
                c,m=pair;result=run(c['code'],prepared[m],n,args.timeout);return c,m,classify(reference_runs[m],result),result
            pairs=[(c,m) for c in retained for m in methods]
            iterable=pool.map(job,pairs) if eligible else ((c,m,'NOT_RUN_COMMON_REFERENCE_INELIGIBLE',None) for c,m in pairs)
            for c,m,status,result in iterable:
                e={k:c[k] for k in ('dataset','task_id','mutant_id','operator','mutant_sha256','ast_identical')};e.update(method=m,status=status,returncode=result['rc'] if result else '')
                executions.append(e);ef.write(json.dumps({**e,'run':result},ensure_ascii=False)+'\n');ef.flush()
            print(f'[{i}/{len(tasks)}] {tid}: {len(retained)} retained; common reference eligibility={eligible}',flush=True)
    write_csv(out/'reference_validation.csv',validation)
    write_csv(out/'execution_outcomes.csv',executions)
    # Common resolved set: exactly those candidates with a conclusive outcome for ALL methods.
    groups=defaultdict(dict)
    for e in executions:groups[e['mutant_id']][e['method']]=e['status']
    common={mid for mid,g in groups.items() if set(g)==set(methods) and all(s in ('KILLED','SURVIVED') for s in g.values())}
    write_csv(out/'common_resolved_manifest.csv',[{k:c[k] for k in ('dataset','task_id','mutant_id','operator','reference_sha256','mutant_sha256','ast_identical')} for c in manifest if c['mutant_id'] in common])
    def summarize(ds,m,operator=None):
        cs=[c for c in manifest if c['dataset']==ds and (operator is None or c['operator']==operator)]
        es=[e for e in executions if e['dataset']==ds and e['method']==m and (operator is None or e['operator']==operator)]
        cnt=Counter(c['generation_status'] for c in cs);st=Counter(e['status'] for e in es)
        eligible=len(es)-st['NOT_RUN_COMMON_REFERENCE_INELIGIBLE'];kk=st['KILLED'];ss=st['SURVIVED'];inc=eligible-kk-ss
        ce=[e for e in es if e['mutant_id'] in common];ck=sum(e['status']=='KILLED' for e in ce);cv=len(ce)
        rate=lambda x,y:round(100*x/y,6) if y else ''
        return dict(dataset=ds,method=m,**({'operator':operator} if operator else {}),attempted_candidates=len(cs),invalid_generation=cnt['INVALID'],duplicate_or_unchanged_source=cnt['DUPLICATE'],retained_generation=cnt['RETAINED'],ast_identical_retained=sum(c['ast_identical'] for c in cs if c['generation_status']=='RETAINED'),equivalence_status='NOT_ASSESSED',manually_excluded_equivalents=0,not_run_common_reference_ineligible=st['NOT_RUN_COMMON_REFERENCE_INELIGIBLE'],attempted_execution=eligible,killed=kk,survived=ss,inconclusive=inc,timeout=st['INCONCLUSIVE_TIMEOUT'],harness_error=st['INCONCLUSIVE_HARNESS'],other_inconclusive=st['INCONCLUSIVE_EXECUTION'],common_resolved=cv,excluded_from_common_due_to_any_method_inconclusive=eligible-cv,common_killed=ck,common_survived=cv-ck,common_pooled_MS_pct=rate(ck,cv),full_attempted_lower_MS_pct=rate(kk,eligible),full_attempted_upper_MS_pct=rate(kk+inc,eligible))
    dataset_summary=[summarize(ds,m) for ds in DATASETS for m in methods]
    operator_summary=[summarize(ds,m,op) for ds in DATASETS for m in methods for op in sorted({c['operator'] for c in manifest if c['dataset']==ds})]
    # Macro average on same common-resolved task cohort, not the old zero-filled mean.
    for row in dataset_summary:
        ds,m=row['dataset'],row['method'];per=defaultdict(list)
        for e in executions:
            if e['dataset']==ds and e['method']==m and e['mutant_id'] in common:per[e['task_id']].append(e['status']=='KILLED')
        row['common_tasks_with_resolved_mutants']=len(per);row['common_macro_MS_pct']=round(100*sum(sum(v)/len(v) for v in per.values())/len(per),6) if per else ''
        row['input_rows']=sum(x['dataset']==ds for x in mapping);row['unmapped_rows']=sum(x['dataset']==ds and not str(x['status']).startswith('MAPPED') for x in mapping)
        row['MS_without_manual_exclusions_pct']=row['common_pooled_MS_pct'];row['MS_with_actual_manual_exclusions_pct']=row['common_pooled_MS_pct'];row['manual_exclusion_sensitivity']='NOT_APPLICABLE_ZERO_EXCLUSIONS'
        row['reference_pass_rows']=sum(x['dataset']==ds and x['method']==m and x['status']=='PASS' for x in validation)
    write_csv(out/'dataset_accounting.csv',dataset_summary);write_csv(out/'operator_accounting.csv',operator_summary)
    checks=[]
    for ds in DATASETS:
        by_method={m:sorted((e['mutant_id'],e['mutant_sha256']) for e in executions if e['dataset']==ds and e['method']==m and e['status']!='NOT_RUN_COMMON_REFERENCE_INELIGIBLE') for m in methods}
        eq=all(v==by_method[methods[0]] for v in by_method.values());has=bool(by_method[methods[0]])
        for m in methods:
            resolved=sorted((e['mutant_id'],e['mutant_sha256']) for e in executions if e['dataset']==ds and e['method']==m and e['mutant_id'] in common)
            checks.append(dict(dataset=ds,method=m,methods_compared=len(methods),attempted_set_size=len(by_method[m]),attempted_set_sha256=digest(json.dumps(by_method[m])),common_resolved_size=len(resolved),common_resolved_sha256=digest(json.dumps(resolved)),identical_attempted_sets='YES' if len(methods)>1 and has and eq else 'NOT_ESTABLISHED',scope='NEW_AUDIT_ONLY'))
    write_csv(out/'common_set_verification.csv',checks)
    # Plain LaTeX table for audit appendix. Values are new-run counts, not historical results.
    def esc(x):return str(x).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')
    cols=['dataset','method','attempted_candidates','invalid_generation','duplicate_or_unchanged_source','retained_generation','not_run_common_reference_ineligible','attempted_execution','killed','survived','inconclusive','common_resolved','common_killed','common_pooled_MS_pct']
    with (out/'dataset_accounting.tex').open('w') as f:
        f.write('%% New audit only; equivalence not assessed; manually excluded equivalents = 0.\n')
        f.write(r'\begin{tabular}{ll'+'r'*(len(cols)-2)+'}\n'+r'\toprule'+'\n')
        f.write('Dataset & Method & Cand. & Invalid & Dup. & Ret. & Not run & Run & Kill & Surv. & Inc. & Common & C.Kill & C.MS (\\%) '+r'\\'+'\n'+r'\midrule'+'\n')
        for r in dataset_summary:f.write(' & '.join(esc(r[c]) if r[c]!='' else '--' for c in cols)+r' \\'+'\n')
        f.write(r'\bottomrule'+'\n'+r'\end{tabular}'+'\n')
    jsonwrite(out/'audit_status.json',{'scope':'NEW_AUDIT_ONLY','input_rows':len(mapping),'mapped_rows':len(tasks),'unmapped_rows':sum(not str(x['status']).startswith('MAPPED') for x in mapping), 'data_mismatch_rows':sum(x['consistency_status']=='DATA_MISMATCH' for x in mapping),'methods':methods,'smoke_test':args.limit is not None,'manual_equivalence_assessment':'NOT_PERFORMED','manually_excluded_equivalents':0,'manual_exclusion_sensitivity':'NOT_APPLICABLE: no manual exclusions','historical_scores_verified':False,'all_methods_identical_attempted_sets':len(methods)>1 and all(x['identical_attempted_sets']=='YES' for x in checks),'unresolved_outcomes':sum(e['status'].startswith('INCONCLUSIVE') for e in executions),'warning':'Review mapping and all exclusions; common resolved score conditions on common reference eligibility and conclusive outcomes. Do not equate it to historical MS.'})
    print('Audit completed. Review mapping, exclusions, and common-set verification before reporting new scores.',flush=True)

if __name__=='__main__':main()

