import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_component_ablation as ab
from protocol.io import write, sha, read
from protocol.refinement import pack

REF = "def inc(x):\n    return x + 1\n"
TEST = "from solution import inc\ndef test_inc():\n    assert inc(1) == 2\n"
REV = "from solution import inc\ndef test_inc():\n    assert inc(2) == 3\n"

def fixture(root, dataset="HumanEval", n=164):
    tasks = [dict(Dataset_ID=f"{dataset}_row_{i}", Functional_Requirement="Return argument plus one.",
                  Method_Signature="def inc(x):") for i in range(n)]
    refs = []
    held = []
    contexts = {}
    candidates = []
    selections = {}
    for t in tasks:
        k = t["Dataset_ID"]
        c = dict(Dataset_ID=k,candidate_order=1,candidate_id=k+":initial:1",Testcases=TEST)
        candidates.append(c)
        contexts[k] = dict(status="OK",context=["Check a positive example."],critic_history=[])
        for field, result in (("initial",dict(status="OK",requested=14,returned=1,candidates=[c])),
                              ("context",contexts[k])):
            ab.atomic(root/"state"/"shared"/k/(field+".json"),
                      dict(input_sha256=ab.digest(t),result_sha256=ab.digest(result),result=result))
        selections[k] = dict(status="OK",selected_candidate_id=c["candidate_id"],representative=TEST,audit=[])
        refs.append(dict(Dataset_ID=k,reference=REF,reference_sha256=sha(REF)))
        code="def inc(x):\n    return x - 1\n"
        held.append(dict(Dataset_ID=k,mutant_id=k+":mut:1",code=code,mutant_sha256=sha(code),
                         reference_sha256=sha(REF),generation_status="RETAINED",manually_excluded=0))
    write(root/"tasks.jsonl",tasks)
    write(root/"initial_candidates.jsonl",candidates)
    ab.atomic(root/"shared_context.json",contexts)
    write(root/"nonoracle"/"representative_tests.jsonl",
          [dict(Dataset_ID=k,Representative_Test=x["representative"]) for k,x in selections.items()])
    write(root/"nonoracle"/"ranking_details.jsonl",[dict(Dataset_ID=k,**x) for k,x in selections.items()])
    ab.atomic(root/"nonoracle"/"generation_frozen.json",dict(selection_sha256=ab.digest(selections)))
    write(root/"pool"/"references.jsonl",refs)
    write(root/"pool"/"heldout_mutants.jsonl",held)
    write(root/"pool"/"ranking_mutants.jsonl",[])
    ab.atomic(root/"protocol.json",dict(task_ids=[t["Dataset_ID"] for t in tasks],
             tasks_sha256=ab.digest(tasks),reference_sha256={r["Dataset_ID"]:r["reference_sha256"] for r in refs},
             ranking_hashes={t["Dataset_ID"]:[] for t in tasks},
             evaluation_hashes={m["Dataset_ID"]:[m["mutant_sha256"]] for m in held},
             model="deepseek-flash",temperature=0))

class Fake:
    def __init__(self):
        self.requests=[]
        self.last_usage=None
    def __call__(self, body):
        req=json.loads(body)
        fields=json.loads(req["messages"][1]["content"])
        self.requests.append(fields)
        self.last_usage={"prompt_tokens":10,"completion_tokens":5}
        system=req["messages"][0]["content"]
        if "Produce abstract" in system:
            answer=pack({"scenarios":["Input 1 returns 2."]})
        elif "read-only reviewer" in system:
            answer=pack({"criteria":[1]*7,"verdict":"PASS","feedback":"No issue."})
        elif "diagnostic information" in system:
            answer=REV
        else:
            answer=TEST
        return answer,"fake-model"

def fake_eval(k, test, ref, mutants, *args):
    assert ref==REF
    assert mutants
    assert test.strip() in (TEST.strip(),REV.strip())
    return dict(Dataset_ID=k, reference_run_status="COMPLETED", reference_suite_pass=True,
                reference_pass=1, reference_fail=0, reference_cases=1,
                attempted_mutants=1,killed=1,survived=0,inconclusive_MS_eligible=0,
                not_MS_eligible=0,MS=100.0,MS_resolved=100.0,FAR=0.0,
                T_fail=1,T_false=0,statement_coverage=100.,branch_coverage=0.),[],[]

class TestComponentAblation(unittest.TestCase):
    def args(self, root, *extra):
        return ab.parser().parse_args(["--dataset","HumanEval","--humaneval-source",str(root/"source"),
                                       "--out",str(root/"out"),*extra])

    def test_check_50_then_run_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fixture(root/"source")
            fake=Fake()
            a=self.args(root,"--limit","50","--check-only")
            data=ab.load_inputs(a,"HumanEval")
            self.assertEqual(len(data[0]),50)
            self.assertEqual(len({ab.uid(t) for t in data[0]}),50)
            ab.run(a,transport=fake)
            self.assertEqual(fake.requests,[])
            self.assertFalse((root/"out").exists())
            a=self.args(root,"--limit","1")
            with patch.object(ab,"evaluate_task",side_effect=fake_eval) as evaluate:
                report=ab.run(a,transport=fake)["HumanEval"]
                self.assertEqual(evaluate.call_count,2) # reuse identical suite execution
                self.assertLessEqual(len(fake.requests),11)
                self.assertEqual(report["prompt_audit_violations"],0)
                self.assertEqual(report["summaries"]["feedback_revision"]["all_task_detection_yield_pct"],100.)
                self.assertEqual(report["paired_contrasts"]["diagnostic_feedback"]["MS"]["n"],1)
                b=report["allocated_and_logical_budgets"]
                self.assertEqual(b["scenario_context_on"]["allocated_calls"],2)
                self.assertEqual(b["direct_two_stage"]["allocated_calls"],2)
                self.assertEqual(b["gate_on"]["allocated_calls"],3)
                self.assertEqual(b["gate_off"]["allocated_calls"],3)
                self.assertEqual(b["feedback_revision"]["allocated_calls"],5)
                self.assertEqual(b["blind_revision"]["allocated_calls"],5)
                self.assertEqual(b["feedback_revision"]["logical_attempted_calls"],5)
                self.assertEqual(b["blind_revision"]["logical_attempted_calls"],5)
                self.assertEqual(sum("fb_v" in x for x in fake.requests),1)
                self.assertTrue(any(x.get("context")==[] for x in fake.requests))
                self.assertTrue((root/"out"/"HumanEval"/"generation_frozen.json").exists())
                count=len(fake.requests)
                a.resume=True
                ab.run(a,transport=fake)
                self.assertEqual(len(fake.requests),count)
                self.assertEqual(evaluate.call_count,2)
            a.max_tokens=123
            with self.assertRaisesRegex(ValueError,"identical inputs"):
                ab.run(a,transport=fake)

    def test_all_three_rosters_50_each(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            flags=[]
            for dataset,(count,_) in ab.DATASETS.items():
                source=root/dataset
                fixture(source,dataset,count)
                flags.extend(["--"+dataset.lower()+"-source",str(source)])
            a=ab.parser().parse_args(["--dataset","all","--limit","50","--check-only","--out",str(root/"out"),*flags])
            with patch("builtins.print"):
                sizes=[len(ab.load_inputs(a,d)[0]) for d in ab.DATASETS]
                fake=Fake()
                ab.run(a,transport=fake)
            self.assertEqual(sizes,[50,50,50])
            self.assertEqual(fake.requests,[])
            self.assertFalse((root/"out").exists())

    def test_blocked_input_and_bad_output_not_resampled(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            a=ab.parser().parse_args([])
            t=dict(Dataset_ID="a",Functional_Requirement="Return x + 1.",Method_Signature="def inc(x):")
            fake=Fake()
            m=ab.Model(a,out,fake)
            e=m.call(t,"direct_draft",dict(r=REF,m=t["Method_Signature"],t_rep=TEST,context=[],count=14),REF)
            self.assertEqual(e["status"],"BLOCKED")
            self.assertFalse(e["attempted"])
            self.assertEqual(len(fake.requests),0)
            self.assertEqual(m.call(t,"direct_draft",dict(r=REF,m=t["Method_Signature"],t_rep=TEST,context=[],count=14),REF),e)
            with self.assertRaisesRegex(ValueError,"Unexpected fields"):
                m.call(t,"direct_final",dict(reference=REF),REF)

    def test_validator_gate_and_feedback_only(self):
        class RejectInitial(Fake):
            def __call__(self,body):
                req=json.loads(body)
                fields=json.loads(req["messages"][1]["content"])
                result=super().__call__(body)
                if "read-only reviewer" in req["messages"][0]["content"]:
                    return (pack(dict(criteria=[1,1,0,1,1,1,1],verdict="FAIL",feedback="Improve the assertion.")),"fake")
                return result
        with tempfile.TemporaryDirectory() as tmp:
            a=ab.parser().parse_args([])
            fake=RejectInitial()
            model=ab.Model(a,Path(tmp),fake)
            t=dict(Dataset_ID="a",Functional_Requirement="Return x plus one.",Method_Signature="def inc(x):",
                   representative=TEST,context=["Check 1."],upstream_ready=True)
            rows=ab.run_task(a,model,t,REF)
            self.assertTrue(rows["gate_off"]["Retained"])
            self.assertFalse(rows["gate_on"]["Retained"])
            self.assertFalse(rows["blind_revision"]["Retained"])
            self.assertFalse(rows["feedback_revision"]["Retained"])
            feedback=[x for x in fake.requests if "fb_v" in x]
            self.assertEqual(len(feedback),1)
            self.assertIn("Improve the assertion",feedback[0]["fb_v"])
            self.assertEqual(len(list((Path(tmp)/"calls"/"a").glob("*.json"))),11)

    def test_hash_validation_and_missing_shared_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fixture(root/"source")
            a=self.args(root,"--limit","1")
            data=ab.load_inputs(a,"HumanEval")
            k=ab.uid(data[0][0])
            ctx_path=root/"source"/"shared_context.json"
            ctx=ab.load(ctx_path)
            ctx[k]={"status":"MODEL_ERROR","error":"original error"}
            ab.atomic(ctx_path,ctx)
            p=root/"source"/"state"/"shared"/k/"context.json"
            c=ab.load(p);c["result"]=ctx[k];c["result_sha256"]=ab.digest(ctx[k]);ab.atomic(p,c)
            x=ab.load_inputs(a,"HumanEval")[0][0]
            self.assertEqual(k,ab.uid(x))
            self.assertFalse(x["upstream_ready"])
            m=ab.Model(a,root/"new",Fake())
            self.assertTrue(all(not row["Retained"] for row in ab.run_task(a,m,x,REF).values()))
            self.assertFalse((root/"new"/"api_cache").exists())
            ctx[k]={"status":"OK","context":["tampered"]}
            ab.atomic(ctx_path,ctx)
            with self.assertRaisesRegex(ValueError,"checkpoint mismatch"):
                ab.load_inputs(a,"HumanEval")

if __name__=="__main__":
    unittest.main()
