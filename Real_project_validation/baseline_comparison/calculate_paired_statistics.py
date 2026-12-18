#!/usr/bin/env python3
"""Compute observed strict-suite outcomes, not inferred effectiveness on missing executions."""
import csv, json, math
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parent
with (ROOT/'paired_task_level_results.csv').open(newline='') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==len({r['task_id'] for r in rows})==50

def summarize(rows):
    pairs=[(int(r['testcopilot_observed_strict_success']),int(r['acr_observed_strict_success'])) for r in rows]
    c=Counter(pairs); n=len(pairs); b=c[1,0]; d=c[0,1]; m=b+d
    p=min(1.,2*sum(math.comb(m,k) for k in range(min(b,d)+1))/2**m) if m else 1.
    delta=np.array([x-y for x,y in pairs]); rng=np.random.default_rng(42)
    bs=delta[rng.integers(0,n,size=(10000,n))].mean(axis=1)
    return dict(n=n,both_success=c[1,1],testcopilot_only=b,acr_only=d,neither_observed_success=c[0,0],testcopilot_success=c[1,1]+b,acr_success=c[1,1]+d,difference_percentage_points=100*float(delta.mean()),exact_mcnemar_two_sided_p=p,paired_percentile_bootstrap_ci95_percentage_points=[round(100*float(v),8) for v in np.quantile(bs,[.025,.975])])

result=dict(endpoint='observed strict suite success; non-executed/invalid/collection outcomes are not observed successes, not proven failures',full_curated_cohort=summarize(rows),execution_status_subset=summarize([r for r in rows if r['execution_status_subset']=='1']),bootstrap=dict(resamples=10000,seed=42,unit='task pair; no repository clustering adjustment'),scope='exploratory, retrospectively curated cohort; TestCopilot classifications are archival, ACR candidates reviewed from archived evidence')
(ROOT/'statistical_summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
