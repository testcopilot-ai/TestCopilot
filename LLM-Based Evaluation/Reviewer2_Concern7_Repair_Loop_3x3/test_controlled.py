"""Synthetic verification only. No network or user-provided test code runs."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
import run_controlled as r

class ControlledSmoke(unittest.TestCase):
    def test_complete_frozen_workflow(self):
        # All 3 datasets, 2 tasks each; 1 shared input deliberately unavailable.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/"new"
            specs={ds:(ds,2,2) for ds in r.DATASETS}
            for ds in specs:
                base=root/ds
                tasks=[];before=[];refs=[];muts=[]
                for k in ("a","b"):
                    code="def toy(x):\n    return x+1\n"
                    mutant="def toy(x):\n    return x-1\n"
                    test="from solution import toy\ndef test_toy():\n    assert toy(2)==3\n"
                    if ds=="MBPP" and k=="b":test=""
                    tasks.append(dict(Dataset_ID=k,Functional_Requirement="Return the input plus one.",Method_Signature="def toy(x):"))
                    before.append(dict(Dataset_ID=k,before=test,scenarios=["Check positive integers"]))
                    refs.append(dict(Dataset_ID=k,reference=code,reference_sha256=r.sha(code)))
                    muts.append(dict(Dataset_ID=k,code=mutant,mutant_id=k+"-m",mutant_sha256=r.sha(mutant),
                                     reference_sha256=r.sha(code),generation_status="RETAINED"))
                r.write(base/"tasks.jsonl",tasks);r.write(base/"nonoracle"/"all_tasks.jsonl",before)
                r.save_json(base/"nonoracle"/"generation_frozen.json",{"results_sha256":r.digest(before)})
                r.write(base/"pool"/"references.jsonl",refs);r.write(base/"pool"/"heldout_mutants.jsonl",muts)
            def fake(args):
                checks=[0]
                def send(body):
                    fields=json.loads(json.loads(body)["messages"][1]["content"])
                    if "fb_s" in fields:
                        return "from solution import toy\ndef test_toy():\n    assert toy(2)==3\n","synthetic-model"
                    checks[0]+=1
                    if checks[0]<3:
                        return '{"criteria":[1,1,0,1,1,1,1],"verdict":"FAIL","feedback":"Improve assertion."}',"synthetic-model"
                    return '{"criteria":[1,1,1,1,1,1,1],"verdict":"PASS","feedback":""}',"synthetic-model"
                send.last_usage={"prompt_tokens":10,"completion_tokens":10,"total_tokens":20}
                return send
            a=SimpleNamespace(root=root,out=out,limit_per_dataset=2,model="synthetic-model",exec_timeout=10.,
                         jobs=4,allow_model_calls=True,allow_test_execution=True,api_timeout=10.,sleep=0)
            def mock_eval(k,test,ref,mutants,*args,**kwargs):
                self.assertIn("assert toy(2)==3",test)
                self.assertEqual(len(mutants),1)
                return dict(reference_suite_pass=True,reference_run_status="COMPLETED",MS=100.0,MS_resolved=100.0,
                            attempted_mutants=1,killed=1,survived=0,inconclusive_MS_eligible=0),[],[]
            with patch.object(r,"DATASETS",specs),patch.object(r,"http_client",fake),patch.object(r,"evaluate_task",mock_eval),patch.object(r,"check_runtime"):
                r.prepare(a);r.generate(a);r.evaluate(a)
            d=pd.read_csv(out/"per_task_ms.csv")
            self.assertEqual(len(d),54)
            self.assertEqual(d.mutation_score.notna().sum(),30)
            self.assertEqual(d.fault_detection_yield.sum(),30)
            self.assertTrue((d.mutation_score.dropna()==1).all())
            self.assertEqual(len(pd.read_csv(out/"paired_statistics.csv")),54)
            f=pd.read_csv(out/"call_accounting.csv")
            ready=f[f.status.ne("UPSTREAM_UNAVAILABLE")]
            self.assertEqual(ready[ready.max_repairs.eq(1)].logical_requests.unique().tolist(),[3])
            self.assertEqual(ready[ready.max_repairs.eq(2)].logical_requests.unique().tolist(),[5])
            self.assertEqual(ready[ready.max_repairs.eq(3)].logical_requests.unique().tolist(),[5])
            actual=pd.read_csv(out/"trajectory_call_accounting.csv")
            self.assertEqual(len(actual),18)
            self.assertEqual(actual.logical_requests.sum(),75)
            self.assertTrue(d[d.max_repairs.eq(1)].mutation_score.isna().all())
            self.assertTrue(d[d.max_repairs.eq(3)&d.retained].execution_reused_from.notna().all())
            self.assertEqual(len(pd.read_csv(out/"repair_loop_summary.csv")),27)
            # Ensure generated LaTeX rows and tabular column count agree.
            tex=(out/"table_xii_controlled.tex").read_text()
            self.assertIn(r"\begin{tabular}{llrrrrrrr}",tex)

    def test_synthetic_literal_mutant_execution(self):
        # Test the score/count logic using a minimal real subprocess. Never used
        # instead of pytest for the actual experiment.
        ref="def toy(x):\n    return x+1\n"
        mutant="def toy(x):\n    return x-1\n"
        test="from solution import toy\ndef test_toy():\n    assert toy(2)==3\n"
        row, outcomes, _=r.evaluate_task("toy",test,ref,
                [dict(code=mutant,mutant_id="toy-m",mutant_sha256=r.sha(mutant))],
                "literal",15,prefilter_reference=True)
        self.assertTrue(row["reference_suite_pass"])
        self.assertEqual(row["MS"],100)
        self.assertEqual(outcomes[0]["outcome"],"KILLED")

    @unittest.skipUnless(importlib.util.find_spec("pytest"), "pytest is unavailable in this environment")
    def test_real_pytest_smoke(self):
        r.check_runtime()

if __name__=="__main__":
    unittest.main()
