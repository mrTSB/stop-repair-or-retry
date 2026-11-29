"""Require all current DEV outcomes to survive the prospective paid-prefix adapter."""
import json,pickle,sys
from pathlib import Path
from contextlib import ExitStack
from types import SimpleNamespace
from threadpoolctl import threadpool_limits
import heldout_adapter as adapter
ROOT=adapter.ROOT
sys.path.insert(0,str(ROOT/'scripts/reproduction'))
import replay_latest as reference
ar,cr,io=reference.a_runtime,reference.c_runtime,reference.io
base=Path(sys.argv[1]);frozen=json.loads((base/'freeze.json').read_text())
models={k:pickle.loads((base/'frozen'/f'{k}.pkl').read_bytes()) for k in ('A','C')}
b_settings=json.loads((base/'frozen/B.json').read_text());counts={}
with cr.original.prior.guard.no_test_reads(),cr.original.prior.guarded.no_model_calls(),threadpool_limits(limits=1):
    folder=reference.RUNS/'development-math-specialization-v1';spec=io.read(folder/'registration.json')
    data,values,*_=ar.inputs(SimpleNamespace(**{k:Path(v) for k,v in spec['paths'].items()}))
    rows,trees,_,observer,*_=data
    models['A'].math.classifier=observer;models['A'].science.classifier=ar.caches.dense_cache(data,values)
    all_expected=json.loads((base.parent/'archive-replay-20261125/final-reports/runs/replay-latest/per-question.json').read_text())
    for row,expected in zip(rows,all_expected['A'],strict=True):
        item,ledger=adapter.replay('A',{**row,'answer':''},trees[row['id']],{},models,b_settings)
        reference.same(item,expected,grade=False);assert item['decisions']==expected['decisions']
        adapter.audit.audit_costs(item,adapter.audit.prefix(trees[row['id']],item['path']),{},ledger,'A')
    counts['A']=len(rows)
    folder=reference.RUNS/'development-bayesian-model-hybrid-v3';spec=io.read(folder/'registration.json')
    with cr.configured():bundle,_,_,_=cr.original.inputs(SimpleNamespace(previous=Path(spec['previous']),output=folder))
    rows,trees,judges,_,caches,_,_,brows,btrees,bjudges,*_=bundle
    for row,expected in zip(brows,all_expected['B'],strict=True):
        item,ledger=adapter.replay('B',{**row,'answer':''},btrees[row['id']],bjudges,models,b_settings)
        reference.same(item,expected,grade=False);assert item['decisions']==expected['decisions']
        paid_reviews={(row['id'],d['path']):bjudges[row['id'],d['path']] for d in item['decisions'] if d['queried']}
        adapter.audit.audit_costs(item,adapter.audit.prefix(btrees[row['id']],item['path']),paid_reviews,ledger,'B')
    counts['B']=len(brows)
    expected_c=json.loads((base.parent/'accuracy-tuning-20261127/result/per-question.json').read_text())
    with ExitStack() as stack:
        for child in models['C'].models.values():
            for parent in child.models if isinstance(child,cr.original.policy.Planner) else [child]:stack.enter_context(cr.original.canonical.cached_model(parent,caches))
        for row,expected in zip(rows,expected_c,strict=True):
            item,ledger=adapter.replay('C',{**row,'answer':''},trees[row['id']],judges,models,b_settings)
            reference.same(item,expected,grade=False);assert item['decisions']==expected['decisions']
            paid_reviews={(row['id'],d['path']):judges[row['id'],d['path']] for d in item['decisions'] if d['queried']}
            adapter.audit.audit_costs(item,adapter.audit.prefix(trees[row['id']],item['path']),paid_reviews,ledger,'C')
    counts['C']=len(rows)
report={'passed':True,'development_paid_prefix_replays':counts,'reference_labels_given_to_policies':False,'test_used':False,'new_neural_calls':0,'independent_cost_audits':sum(counts.values()),
        'adapter_sha256':io.sha(adapter.__file__),'test_source_sha256':io.sha(__file__)}
(base/'adapter-development-audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
