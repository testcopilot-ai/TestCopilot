"""Build new deterministic ranking mutants disjoint by source and normalized AST
from the archived evaluation mutants. No test execution or equivalence judgments.
"""
import ast
import copy
from collections import Counter
from .io import sha, write, obj, uid, read, index, reference_map, mutant_map
from pathlib import Path

def normalized(code):
    return ast.dump(ast.parse(code),include_attributes=False)

# New supplementary ranking pool: use alternate operators from the manuscript's
# comparison, arithmetic, Boolean, unary-negation-removal, constant families.
COMPARE=(ast.Eq,ast.NotEq,ast.Lt,ast.LtE,ast.Gt,ast.GtE)
ARITHMETIC=(ast.Add,ast.Sub,ast.Mult,ast.Div,ast.FloorDiv,ast.Mod)
def sites(tree):
    for node in ast.walk(tree):
        if isinstance(node,ast.Compare):
            for i,op in enumerate(node.ops):
                group=COMPARE if type(op) in COMPARE else ((ast.Is,ast.IsNot) if isinstance(op,(ast.Is,ast.IsNot)) else (ast.In,ast.NotIn))
                for typ in group:
                    if type(op)!=typ:
                        yield node,("ops",i,typ()),f"Compare {type(op).__name__}->{typ.__name__}"
        elif isinstance(node,ast.BinOp) and type(node.op) in ARITHMETIC:
            for typ in ARITHMETIC:
                if type(node.op)!=typ:
                    yield node,("op",None,typ()),f"BinOp {type(node.op).__name__}->{typ.__name__}"
        elif isinstance(node,ast.BoolOp):
            typ=ast.Or if isinstance(node.op,ast.And) else ast.And
            yield node,("op",None,typ()),f"BoolOp {type(node.op).__name__}->{typ.__name__}"
        elif isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.Not):
            yield node,("replace",None,copy.deepcopy(node.operand)),"UnaryOp remove Not"
        elif isinstance(node,ast.Constant):
            value=node.value
            if type(value) is bool: alternatives=[not value]
            elif type(value) is int:alternatives=[0,1,value+1,value-1]
            elif type(value) is float:alternatives=[0.0,1.0,value+1.0,value-1.0]
            else:continue
            for v in dict.fromkeys(alternatives):
                if v!=value:
                    yield node,("replace",None,ast.Constant(value=v)),f"Constant {value!r}->{v!r}"

def apply_node(tree,node,operation):
    originals=list(ast.walk(tree))
    new=copy.deepcopy(tree)
    new_nodes=list(ast.walk(new))
    wanted=new_nodes[originals.index(node)]
    field,index_num,value=operation
    if field=="replace":
        class Replace(ast.NodeTransformer):
            def visit(self,n):
                if n is wanted:return copy.deepcopy(value)
                return super().visit(n)
        new=Replace().visit(new)
    elif index_num is None:
        setattr(wanted,field,copy.deepcopy(value))
    else:
        getattr(wanted,field)[index_num]=copy.deepcopy(value)
    ast.fix_missing_locations(new)
    return ast.unparse(new)+"\n"

def build_pool(refs,heldout,cap=10,seed=42):
    rank=[]; manifest=[]; totals=[]
    for k,code in refs.items():
        tree=ast.parse(code)
        seen={normalized(code)}
        final_ast={normalized(x["code"]) for x in heldout[k]}
        final_hash={sha(x["code"]) for x in heldout[k]}
        eligible=[]
        for i,(node,op,desc) in enumerate(sites(tree),1):
            record=dict(Dataset_ID=k,mutant_id=f"{k}:rank:{i}",operator=desc,reference_sha256=sha(code),
                        equivalence_status="NOT_ASSESSED",manually_excluded=0)
            try:
                changed=apply_node(tree,node,op)
                compile(changed,"<ranking-mutant>","exec")
                ast_key=normalized(changed);h=sha(changed)
                record.update(code=changed,mutant_sha256=h,normalized_ast_sha256=sha(ast_key))
                if ast_key in final_ast or h in final_hash:record["generation_status"]="EXCLUDED_HELDOUT_OVERLAP"
                elif ast_key in seen:record["generation_status"]="DUPLICATE_OR_UNCHANGED"
                else:
                    seen.add(ast_key)
                    record["generation_status"]="ELIGIBLE"
                    eligible.append(record)
            except (ValueError,SyntaxError,TypeError,OverflowError,RecursionError) as e:
                record.update(generation_status="INVALID",generation_reason=str(e))
            manifest.append(record)
        order=sorted(eligible,key=lambda x:sha(str(seed)+":"+x["mutant_sha256"]))
        for i,m in enumerate(order):
            m["generation_status"]="RETAINED" if i<cap else "NOT_SELECTED_FIXED_CAP"
            if i<cap:rank.append(m)
        totals.append(dict(Dataset_ID=k,rank_pool=min(len(order),cap),heldout_pool=len(heldout[k]),
                          eligible_ranking_variants=len(order)))
    return rank,manifest,totals

def check_disjoint(refs,rank,heldout):
    rows=[]
    for k in refs:
        a=rank[k];b=heldout[k]
        ra={normalized(x["code"]) for x in a};fa={normalized(x["code"]) for x in b}
        overlap=ra&fa
        if overlap or {sha(x["code"]) for x in a}&{sha(x["code"]) for x in b}:
            raise ValueError(f"{k}: overlap between ranking and final pools")
        rows.append(dict(Dataset_ID=k,ranking_mutants=len(a),evaluation_mutants=len(b),
                         normalized_ast_overlap=0,source_hash_overlap=0))
    return rows

def create_data(directory):
    p=Path(directory)
    refs=reference_map(p/"references.jsonl")
    final=mutant_map(p/"evaluation_mutants.jsonl",refs)
    ranking,manifest,totals=build_pool(refs,final)
    write(p/"ranking_mutants.jsonl",ranking)
    write(p/"ranking_generation_manifest.jsonl",manifest)
    write(p/"pool_accounting.csv",totals)
    r=mutant_map(p/"ranking_mutants.jsonl",refs)
    write(p/"pool_disjointness.csv",check_disjoint(refs,r,final))
    return totals
