"""Exercise new Complete acquisition against every archived DEV receipt."""
import io,json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
import heldout_adapter as a
sys.path.insert(0,str(a.ROOT/'scripts/reproduction'))
import replay_latest as ref
base=Path(sys.argv[1]);folder=ref.RUNS/'development-math-specialization-v1'
spec=ref.io.read(folder/'registration.json');data,*_=ref.a_runtime.inputs(SimpleNamespace(**{k:Path(v) for k,v in spec['paths'].items()}))
rows,trees,*_=data
raw=a.serial.strict_records(ref.RUNS/'development-complete-actions-v1/raw-generations.jsonl')
lookup={r['request_sha256']:r for r in raw}
used=[]
def request(endpoint,payload):
 key=a.serial.fingerprint({'endpoint':endpoint,'payload':payload});used.append(key)
 return json.loads(json.dumps(lookup[key]['response']))
store=a.parallel.ResponseStore(streams={name:tempfile.TemporaryFile(mode="w+") for name in a.serial.STORES})
for row in rows:
 for path,node in trees[row['id']].items():
  if path in a.serial.PLAIN:store.append('plain',row['id'],'solver',path,node)
journal=a.parallel.RequestJournal(request,tempfile.TemporaryFile(mode="w+"),records=raw,slots=2)
acquire=a.Acquisition(store,journal);checks=0
for row in rows:
 if row['subject']=='math':continue
 public={**row,'answer':''}
 for path in a.completion.PATHS:
  actual=acquire.ensure(public,'plain','solver',path)
  expected=trees[row['id']][path]
  if actual!=expected:raise ValueError('Complete acquisition differs: '+repr({k:(actual.get(k),expected.get(k)) for k in actual.keys()|expected.keys() if actual.get(k)!=expected.get(k)}))
  checks+=1
report={'passed':True,'development_complete_receipts':checks,'physical_requests':len(used),'network_calls':0,'test_used':False}
(base/'acquisition-development-audit.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
