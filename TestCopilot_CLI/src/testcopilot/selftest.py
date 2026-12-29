"""Offline checks using original, deliberately synthetic test and reference code."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from . import cli, context
from .protocol import io, refinement, evaluation, pools

TASK={"Dataset_ID":"Demo:1","Functional_Requirement":"Return x plus one.", "Method_Signature":"def increment(x: int) -> int"}
TEST="from solution import increment\ndef test_inc():\n    assert increment(2) == 3\n"
REF="def increment(x):\n    return x+1\n"
MUT="def increment(x):\n    return x-1\n"

class Vector:
    def __matmul__(self,other):return 0.7
class Embed:
    def encode(self,items,normalize_embeddings=True):return [Vector() for _ in items]
def result(score=1,feedback=""):
    return json.dumps({"criteria":[score]*7,"verdict":"PASS" if score else "FAIL","feedback":feedback})

class Tests(unittest.TestCase):
    def test_strict_signature_and_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"tasks.jsonl"
            io.write(p,[dict(TASK,Code=REF,Buggy_Code=MUT,Mutants="secret")])
            self.assertEqual(io.task_rows(p),[TASK])
            io.write(p,[TASK,TASK])
            with self.assertRaises(ValueError):io.task_rows(p)

    def test_refinement_final_check(self):
        opts=cli.args_for(cli.config(),"validation")
        sequence=iter([result(0,"repair required"),TEST,result(0,"repair required"),TEST,result(0,"repair required"),TEST,result()])
        bodies=[]
        def send(body):
            bodies.append(json.loads(body));return next(sequence)
        row=refinement.process(refinement.Task("Demo:1",TASK["Functional_Requirement"],TASK["Method_Signature"],"Normal",TEST),opts,send)
        self.assertEqual(row["Status"],"PASS")
        self.assertEqual((row["Repair_Attempts"],row["Validation_Calls"]),(3,4))
        for x in bodies:
            data=json.loads(x["messages"][1]["content"])
            self.assertTrue(set(data)<= {"r","m","s","t","fb_s","fb_v","k"})
            self.assertNotIn(REF,x["messages"][1]["content"])
        self.assertEqual(row["Final_Candidate"],TEST.strip())

    def test_refinement_static_failure(self):
        opts=cli.args_for(cli.config(),"validation");calls=[]
        def send(body):
            d=json.loads(body);calls.append(json.loads(d["messages"][1]["content"]))
            return TEST if len(calls)==1 else result()
        row=refinement.process(refinement.Task("Demo:1",TASK["Functional_Requirement"],TASK["Method_Signature"],"Normal","broken syntax !"),opts,send)
        self.assertEqual(row["Status"],"PASS")
        self.assertEqual((row["Repair_Attempts"],row["Validation_Calls"]),(1,1))
        self.assertIn("fb_s",calls[0])
        self.assertEqual(set(calls[1]),{"r","m","s","t"})

    def test_verdict_consistency(self):
        with self.assertRaises(refinement.ModelError):
            refinement.validation_result('{"criteria":[1,1,1,1,1,1,0],"verdict":"PASS","feedback":"bad"}')

    def test_context_threshold_and_rewrite(self):
        opts=cli.args_for(cli.config(),"generation");opts.context_top_k=1
        resp=iter([{"cues":["bad cue"]},{"output":"g0"},{"score":.85,"feedback":"contradiction"},{"query":"alternate"},{"cues":["valid cue"]},{"output":"g1"},{"score":.90,"feedback":"ok"}])
        requests=[]
        def send(body):
            requests.append(json.loads(json.loads(body)["messages"][1]["content"]))
            return json.dumps(next(resp))
        with tempfile.TemporaryDirectory() as tmp:
            gen=context.SCGF(opts,send,Path(tmp)/"trace.jsonl",embed=Embed(),nli=lambda cues,fb:[True for _ in cues])
            ctx,hist=gen.synthesize(TASK)
            self.assertEqual(ctx,["valid cue"]);self.assertEqual(len(hist),2)
            self.assertEqual(hist[0]["rewritten_query"],"alternate")
            self.assertEqual(requests[5]["r"],TASK["Functional_Requirement"])
            self.assertEqual(requests[6]["output"],"g1")

    def test_disjoint_ranking_pool(self):
        refs={"Demo:1":REF}; held={"Demo:1":[{"code":MUT}]}
        rank,manifest,_=pools.build_pool(refs,held,cap=3)
        self.assertEqual(pools.check_disjoint(refs,{"Demo:1":rank},held)[0]["normalized_ast_overlap"],0)
        self.assertTrue(manifest)

    def test_offline_outcomes(self):
        mutants=[{"code":MUT,"mutant_id":"m1","mutant_sha256":io.sha(MUT)}]
        row,_,_=evaluation.evaluate_task("Demo:1",TEST,REF,mutants,"literal",10)
        self.assertEqual(row["MS"],100)
        self.assertEqual(row["FAR"],0)
        bad=TEST.replace("== 3","== 999")
        row,_,_=evaluation.evaluate_task("Demo:1",bad,REF,mutants,"literal",10)
        self.assertIsNone(row["MS"])
        self.assertEqual(row["FAR"],100)
    def test_pipeline_cli_mock(self):
        class FakeSender:
            def __init__(self,opts,log,budget,role):self.role=role
            def __call__(self,body):
                p=json.loads(body);sys=p["messages"][0]["content"]
                if self.role=="validation":return result()
                if self.role=="repair":return TEST
                if "independent, compact" in sys:return json.dumps({"candidates":[TEST]})
                if "Synthesize short behavioral" in sys:return '{"cues":["Check positive integers."]}'
                if "Generate a short requirement-grounded" in sys:return '{"output":"Check x+1."}'
                if "Evaluate the generated behavioral" in sys:return '{"score":0.99,"feedback":"ok"}'
                if "Generate requirement-level" in sys:return '{"scenarios":["Input 2, expected 3."]}'
                if "Instantiate the abstract" in sys:return TEST
                raise AssertionError(sys)
        def gen(c,out):
            opts=cli.args_for(c,"generation")
            return context.SCGF(opts,FakeSender(opts,None,None,"generation"),out/"generation_trace.jsonl",embed=Embed())
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);io.write(d/"tasks.jsonl",[TASK])
            with patch.object(cli,"Sender",FakeSender),patch.object(cli,"make_generator",gen):
                self.assertEqual(cli.main(["run","--input",str(d/"tasks.jsonl"),"--out",str(d/"run"),"--allow-model-calls"]),0)
            self.assertEqual(io.read(d/"run/retained_tests.jsonl")[0]["Status"],"PASS")
            self.assertEqual(io.read(d/"run/scenario_generated_tests.jsonl")[0]["Testcases"],TEST.strip())
            self.assertEqual(cli.main(["run","--input",str(d/"tasks.jsonl"),"--out",str(d/"dry"),"--dry-run"]),0)
            self.assertFalse((d/"dry/model_calls.jsonl").exists())

    def test_explicit_import_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            source=dict(TASK,Code=REF,Scenarios=["Input 2, output 3"],Testcases=TEST)
            io.write(d/"raw.jsonl",[source])
            result=cli.main(["import-data","--input",str(d/"raw.jsonl"),"--out",str(d/"mapped"),
                "--dataset","HumanEval","--id-column","Dataset_ID","--requirement-column","Functional_Requirement",
                "--signature-column","Method_Signature","--reference-column","Code","--candidate-column","Testcases","--scenario-column","Scenarios"])
            self.assertEqual(result,0)
            self.assertEqual(io.read(d/"mapped/tasks.jsonl"),[TASK])
            self.assertEqual(json.loads(io.read(d/"mapped/existing_candidates.jsonl")[0]["Scenarios"]),source["Scenarios"])
            self.assertEqual(io.reference_map(d/"mapped/references.jsonl"),{"Demo:1":REF})
            self.assertEqual(cli.main(["export-tests","--input",str(d/"mapped/existing_candidates.jsonl"),"--out",str(d/"export")]),0)
            filename=io.read(d/"export/export_index.jsonl")[0]["filename"]
            self.assertEqual((d/"export"/filename).read_text().strip(),TEST.strip())

    @unittest.skipUnless(__import__("importlib").util.find_spec("pytest"),"pytest optional extra not installed")
    def test_real_pytest_runner(self):
        mutants=[{"code":MUT,"mutant_id":"m1","mutant_sha256":io.sha(MUT)}]
        row,_,_=evaluation.evaluate_task("Demo:1",TEST,REF,mutants,"pytest",20)
        self.assertEqual(row["MS"],100)
        self.assertEqual(row["FAR"],0)

def run():
    res=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    return 0 if res.wasSuccessful() else 1

if __name__=="__main__":
    raise SystemExit(run())
