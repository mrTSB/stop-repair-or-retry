"""Collect current frozen A/B/C prospectively; no test references or grading.

Called by a bounded Modal local entrypoint, with the exact upstream request
function. New output journals are durable and resumable; completed generations
are never replaced. This file does not select or fit any policy.
"""
from contextlib import contextmanager,ExitStack
from concurrent.futures import ThreadPoolExecutor,as_completed
import builtins,hashlib,io,json,pickle,sys,threading,time
from pathlib import Path
import heldout_adapter as adapter


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


@contextmanager
def no_reference_files():
    old_open,old_io=builtins.open,io.open
    def guarded(original):
        def open_file(file,*args,**kwargs):
            if isinstance(file,(str,bytes,Path)):
                name=Path(file).name
                if name in ('test-questions.jsonl','test.jsonl'):
                    raise ValueError('Reserved reference file is forbidden during inference')
            return original(file,*args,**kwargs)
        return open_file
    builtins.open=guarded(old_open);io.open=guarded(old_io)
    try:yield
    finally:builtins.open,io.open=old_open,old_io


def verify_freeze(base):
    spec=json.loads((base/'freeze.json').read_text())
    for name,digest in spec['frozen_files'].items():
        if sha(base/'frozen'/name)!=digest:raise ValueError('Frozen checkpoint/public split changed: '+name)
    if spec['test_count']!=1024:raise ValueError('Full registered panel required')
    return spec


@contextmanager
def shared_neural_assets(models,device):
    # Pool identical encoder weights/tokenizers, never outputs across unlike
    # adapters. Observers retain their original methods, classes and parameters.
    pool={};restore=[];seen=set()
    try:
        for model in models.values():
            for _,observer in adapter.observer_slots(model):
                if id(observer) in seen:continue
                seen.add(id(observer));observer.device=device
                original=observer.load;owned='load' in vars(observer);previous=vars(observer).get('load')
                key=(sha(Path(observer.directory)/'recipe.json'),device)
                def load(current=observer,original=original,key=key):
                    if key not in pool:
                        original()
                        pool[key]={name:getattr(current,name) for name in ('_model','_tokenizer','_recipe','_retriever','_backgrounds') if hasattr(current,name)}
                    else:
                        for name,value in pool[key].items():setattr(current,name,value)
                observer.load=load;restore.append((observer,owned,previous))
        for observer,_,_ in restore:observer.load()
        yield
    finally:
        for observer,owned,previous in restore:
            if owned:observer.load=previous
            else:del observer.load


def run(base,request,device='cpu',workers=2,wall_seconds=10000):
    base=Path(base);frozen=verify_freeze(base)
    protocol=json.loads((base/'protocol.json').read_text())
    for filename,digest in protocol['sealed_code'].items():
        if sha(filename)!=digest:raise ValueError('Prespecified code changed: '+filename)
    for name in ('neural-smoke.json','acquisition-development-audit.json','input-integrity-before.json'):
        if not json.loads((base/name).read_text())['passed']:raise ValueError('Preflight prerequisite failed: '+name)
    audit=json.loads((base/'adapter-development-audit.json').read_text())
    if not audit['passed'] or audit['adapter_sha256']!=sha(adapter.__file__):raise ValueError('Adapter lacks matching DEV audit')
    run=base/'collection';run.mkdir(exist_ok=True)
    contract={'freeze_sha256':sha(base/'freeze.json'),'adapter_sha256':sha(adapter.__file__),
              'collector_sha256':sha(__file__),'protocol_sha256':sha(base/'protocol.json'),'methods':['A','B','C'],'questions':1024,
              'labels_forbidden':True,'new_policy_fitting':False,'device':device,'workers':workers,
              'wall_seconds_cap':wall_seconds,'started_unix':time.time()}
    registration=run/'registration.json'
    if registration.exists():
        old=json.loads(registration.read_text())
        for k in ('freeze_sha256','adapter_sha256','collector_sha256','protocol_sha256','methods','questions','device'):
            if old[k]!=contract[k]:raise ValueError('Resume contract changed: '+k)
    else:registration.write_text(json.dumps(contract,indent=2))
    started=time.monotonic();policy_lock=threading.RLock();requests_stop=threading.Event()
    def bounded_request(endpoint,payload=None):
        if requests_stop.is_set() or time.monotonic()-started>=wall_seconds:
            raise RuntimeError('Budget/time cap: retain ungraded receipts; do not grade a partial panel')
        return request(endpoint,payload)
    with no_reference_files(),ExitStack() as stack:
        models={k:pickle.loads((base/'frozen'/f'{k}.pkl').read_bytes()) for k in ('A','C')}
        settings=json.loads((base/'frozen/B.json').read_text())
        rows=[json.loads(line) for line in (base/'frozen/test-public.jsonl').read_text().splitlines()]
        if len(rows)!=1024 or len({r['id'] for r in rows})!=1024 or any(r.get('answer') for r in rows):raise ValueError('Full unique label-free panel required')
        bank_paths={s:run/(s+'.jsonl') for s in adapter.serial.STORES}
        streams={s:stack.enter_context(path.open('a')) for s,path in bank_paths.items()}
        records={s:adapter.serial.strict_records(path) for s,path in bank_paths.items()}
        raw_path=run/'raw-generations.jsonl';raw=adapter.serial.strict_records(raw_path)
        raw_stream=stack.enter_context(raw_path.open('a'))
        journal=adapter.parallel.RequestJournal(bounded_request,raw_stream,records=raw,slots=2)
        store=adapter.parallel.ResponseStore(streams,records)
        acquisition=adapter.Acquisition(store,journal)
        decision_path=run/'decisions.jsonl';decisions=adapter.serial.strict_records(decision_path)
        ledger=adapter.parallel.DecisionLedger(stack.enter_context(decision_path.open('a')),decisions)
        stack.enter_context(shared_neural_assets(models,device))
        def question(row):
            for method in ('A','B','C'):
                key=(row['id'],method)
                if ledger.contains(key):continue
                result=adapter.decide(method,row,store,acquisition,models,settings,policy_lock)
                ledger.append(result)
            return row['id']
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(question,row) for row in rows]
            try:
                for i,future in enumerate(as_completed(futures),1):
                    future.result()
                    receipt={'completed_questions':i,'total':1024,'decisions':len(ledger.snapshot()),'elapsed_seconds':time.monotonic()-started,'graded':False}
                    (run/'progress.json').write_text(json.dumps(receipt));print(receipt,flush=True)
            except BaseException:
                requests_stop.set()
                for future in futures:future.cancel()
                raise
        snapshot=ledger.snapshot()
        if set(snapshot)!={(r['id'],m) for r in rows for m in ('A','B','C')}:raise ValueError('Incomplete policy panel')
        # Every saved decision is checked again using only its paid prefix.
        by_id={r['id']:r for r in rows}
        for (qid,method),record in snapshot.items():
            bank='plain' if method=='A' else 'strong';tree,reviews=store.view(qid,bank)
            item,neural=adapter.replay(method,by_id[qid],tree,reviews,models,settings)
            if item!=record['item'] or neural!=record['neural_receipts']:raise ValueError('Final blind replay differs')
            adapter.validate_paid(by_id[qid],method,item,neural,tree,reviews,journal)
        caches={}
        for family,model in models.items():
            caches[family]={slot:{'cache':observer._cache,'dense_cache':getattr(observer,'_dense_cache',{}),'recipe_sha256':sha(Path(observer.directory)/'recipe.json')} for slot,observer in adapter.observer_slots(model)}
        (run/'neural-caches.pkl').write_bytes(pickle.dumps(caches,protocol=5))
        for stream in [*streams.values(),raw_stream]:stream.flush()
    verify_freeze(base)
    complete={'passed':True,'ungraded':True,'questions':1024,'policy_outcomes':3072,
              'full_paid_prefix_replay_passed':True,'test_labels_decoded':False,
              'freeze_sha256':sha(base/'freeze.json'),'registration_sha256':sha(registration),
              'digests':{p.name:sha(p) for p in run.iterdir() if p.is_file() and p.name!='complete.json'}}
    (run/'complete.json').write_text(json.dumps(complete,indent=2));print(complete,flush=True)
