"""Fresh-forward check on DEV only, never reads held-out references."""
import json,pickle,sys,time
from pathlib import Path
import numpy as np
from types import SimpleNamespace
import heldout_adapter as adapter
from collect_current_heldout import shared_neural_assets
sys.path.insert(0,str(adapter.ROOT/'scripts/reproduction'))
import replay_latest as reference
base=Path(sys.argv[1]);start=time.monotonic()
models={k:pickle.loads((base/'frozen'/f'{k}.pkl').read_bytes()) for k in ('A','C')}
folder=reference.RUNS/'development-math-specialization-v1';spec=reference.io.read(folder/'registration.json')
data,values,*_=reference.a_runtime.inputs(SimpleNamespace(**{k:Path(v) for k,v in spec['paths'].items()}))
rows,trees,_,cached,*_=data
report=[]
with shared_neural_assets(models,'cpu'):
 for subject in ('math','chemistry','physics'):
  row=next(r for r in rows if r['subject']==subject);public={**row,'answer':''};tree={'':trees[row['id']]['']}
  obs=models['A'].math.classifier if subject=='math' else models['A'].science.classifier
  t=time.monotonic();actual=obs.values(public,'',tree)
  expected=cached.values(public,'',tree)
  diffs=[float(np.max(np.abs(np.asarray(a)-np.asarray(b)))) for a,b in zip(actual,expected,strict=True)]
  for a,b in zip(actual,expected,strict=True):np.testing.assert_allclose(a,b,rtol=1e-4,atol=1e-4)
  report.append({'subject':subject,'seconds':time.monotonic()-t,'max_absolute_difference_by_output':diffs,'token_slots':int(actual[-1])})
  print(report[-1],flush=True)
 result={'passed':True,'test_used':False,'scope':'Fresh current A observer CPU forwards compared with archived DEV observations; assets shared with C','checks':report,'total_seconds':time.monotonic()-start,'encoder_objects':len({id(o._model) for m in models.values() for _,o in adapter.observer_slots(m)})}
 (base/'neural-smoke.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
