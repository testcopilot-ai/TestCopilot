"""Subprocess entry point. Test source is executable Python: use a disposable environment."""
import sys
import os
import json
import math
import ast
import copy
import types
from pathlib import Path

def limited_resources():
    if os.name=="posix":
        import resource
        for name, maxval in [("RLIMIT_AS",2*1024**3),("RLIMIT_FSIZE",20*1024**2),("RLIMIT_CORE",0)]:
            try:
                which=getattr(resource,name)
                _,hard=resource.getrlimit(which)
                resource.setrlimit(which,(maxval if hard<0 else min(maxval,hard),hard))
            except (AttributeError,OSError,ValueError):
                pass

def literal():
    """Limited replay for archived plain functions with literal pytest parametrization."""
    source=Path("test_candidate.py").read_text(encoding="utf-8")
    tree=ast.parse(source)
    # Reject unsupported pytest features rather than approximating their behavior.
    for n in ast.walk(tree):
        if isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name) and n.value.id=="pytest":
            if n.attr not in ("mark","approx"):
                raise ValueError("Unsupported pytest feature in literal replay: "+n.attr)
    functions=[]
    for n in tree.body:
        if isinstance(n,ast.FunctionDef) and n.name.startswith("test_"):
            params=[]
            if n.decorator_list:
                if len(n.decorator_list)!=1:
                    raise ValueError("Only one literal parametrize decorator is supported")
                d=n.decorator_list[0]
                if not isinstance(d,ast.Call) or ast.unparse(d.func)!="pytest.mark.parametrize" or len(d.args)!=2 or d.keywords:
                    raise ValueError("Unsupported parametrization")
                names=ast.literal_eval(d.args[0])
                names=[s.strip() for s in names.split(",")] if isinstance(names,str) else names
                vals=ast.literal_eval(d.args[1])
                params=[(f"{n.name}[{i}]",dict(zip(names,v if len(names)>1 else (v,),strict=True))) for i,v in enumerate(vals)]
            else:
                if n.args.args or n.args.posonlyargs or n.args.kwonlyargs:
                    raise ValueError("Fixtures are not supported by literal replay")
                params=[(n.name,{})]
            functions.append((n.name,params))
    if not functions:
        raise ValueError("No plain test functions")
    pytest=types.ModuleType("pytest")
    pytest.mark=types.SimpleNamespace(parametrize=lambda *a,**kw:lambda f:f)
    class Approx:
        def __init__(self,expected,rel=None,abs=None,nan_ok=False):
            if not isinstance(expected,(int,float)) or nan_ok:
                raise ValueError("Only ordinary scalar approx supported")
            self.expected=expected;self.rel=rel;self.abs=abs
        def __eq__(self,actual):
            e=self.expected
            if actual==e:return True
            if not isinstance(actual,(int,float)) or not math.isfinite(e) or not math.isfinite(actual):return False
            tol=max(self.abs if self.abs is not None else 1e-12, abs(e)*(self.rel if self.rel is not None else (0 if self.abs is not None else 1e-6)))
            return abs(actual-e)<=tol
    pytest.approx=Approx
    sys.modules["pytest"]=pytest
    env={"__name__":"test_candidate","__file__":str(Path("test_candidate.py").resolve())}
    exec(compile(tree,"test_candidate.py","exec"),env)
    results={}
    for name,params in functions:
        for label,kwargs in params:
            try:
                env[name](**copy.deepcopy(kwargs))
                results[label]={"status":"PASS"}
            except Exception as e:
                results[label]={"status":"FAIL","detail":f"{type(e).__name__}: {str(e)[:500]}"}
    Path("literal_outcomes.json").write_text(json.dumps(results),encoding="utf-8")

def real_pytest(coverage_enabled):
    import pytest
    cov=None
    if coverage_enabled:
        import coverage
        cov=coverage.Coverage(branch=True,include=[str(Path("solution.py").resolve())],data_file=".coverage")
        cov.start()
    target=os.environ.get("AUDIT_TARGET","")
    source=str(Path("solution.py").resolve())
    hit=False
    def profile(frame,event,arg):
        nonlocal hit
        if event=="call" and frame.f_code.co_name==target and frame.f_code.co_filename==source:
            hit=True
    if target:sys.setprofile(profile)
    try:
        code=pytest.main(["-q","--disable-warnings","-p","no:cacheprovider","--junitxml=outcomes.xml","test_candidate.py"])
    finally:
        if target:
            sys.setprofile(None)
            Path("focal_hit.txt").write_text("1" if hit else "0")
        if cov:
            cov.stop()
            cov.save()
            try:
                cov.json_report(outfile="coverage.json")
            except coverage.exceptions.CoverageException:
                pass
    return int(code)

if __name__=="__main__":
    limited_resources()
    sys.path.insert(0,os.getcwd())
    if sys.argv[1]=="literal":
        literal()
    else:
        raise SystemExit(real_pytest(sys.argv[2]=="coverage"))
