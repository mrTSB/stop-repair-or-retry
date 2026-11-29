"""Prospective support for the exact current A/B/C; no policy changes.

Adds traversal of A.math/A.science and Bayesian parent lists to the existing
paid-prefix auditor, and uses the original Complete-action request/parser.
Reference labels are never accepted by collection or decision functions.
"""
from contextlib import contextmanager
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/controller-semantic-hillclimb/followup/round2'))
import continuous_completion_pomdp as a_policy
import bayesian_model_hybrid as c_policy
import subject_expert_hybrid as b_policy
import prospective_audit as audit
import prospective_collect as serial
import prospective_parallel as parallel
import science_complete_actions as completion


def observer_slots(model):
    result=[];seen=set()
    def visit(x,path):
        if id(x) in seen:return
        seen.add(id(x))
        if hasattr(x,'directory'):
            result.append((path,x));return
        for attr in ('classifier','base','mentor','regular','math','science'):
            child=getattr(x,attr,None)
            if child is not None:visit(child,path+'.'+attr)
        for attr in ('models','components'):
            children=getattr(x,attr,None)
            if isinstance(children,dict):
                for key,child in sorted(children.items()):visit(child,path+'.'+attr+'.'+str(key))
            elif isinstance(children,(tuple,list)):
                for key,child in enumerate(children):visit(child,path+'.'+attr+'.'+str(key))
    visit(model,'model')
    if not result:raise ValueError('No observers found')
    return result


@contextmanager
def supported_auditor():
    previous=audit.observer_slots
    audit.observer_slots=observer_slots
    try:yield
    finally:audit.observer_slots=previous


def function(method,models,b_settings):
    if method=='A':return lambda row,tree,reviews:a_policy.evaluate(row,tree,reviews,models['A'],{},'A')
    if method=='B':return lambda row,tree,reviews:b_policy.evaluate_B(row,tree,reviews,b_settings)
    if method=='C':return lambda row,tree,reviews:c_policy.routed(row,tree,reviews,models['C'],{},'C')
    raise ValueError('Only the three frozen controllers are registered')


def replay(method,row,tree,reviews,models,b_settings):
    if row.get('answer'):raise ValueError('Reference label reached prospective controller')
    with supported_auditor():
        return audit.replay_paid_inputs(function(method,models,b_settings),row,tree,reviews,method,models.get(method))


class Acquisition(parallel.Acquisition):
    def ensure(self,row,name,kind,path):
        if kind!='solver' or not path.endswith('complete'):
            return super().ensure(row,name,kind,path)
        if row.get('answer') or row['subject'] not in ('chemistry','physics') or path not in completion.PATHS:
            raise ValueError('Only registered terminal science Complete paths are allowed')
        with self.keys.get((row['id'],'plain',kind,path)):
            existing=self.store.known['plain'].get((row['id'],kind,path))
            if existing is not None:return existing
            if self.request is None:raise serial.MissingObservation(kind,path)
            prefix=path.rsplit('/',1)[0] if '/' in path else ''
            self.ensure(row,'plain','solver',prefix)
            tree,_=self.store.view(row['id'],'plain')
            payload,_=completion.pilot.request_payload(row,prefix,tree)
            self.request('/api/generate',payload)
            key=serial.fingerprint({'endpoint':'/api/generate','payload':payload})
            raw=self.request.known[key]
            logical=completion.logical_record(row,prefix,tree,raw,False)
            node=logical['response']
            self.store.append('plain',row['id'],'solver',path,node)
            return node


def validate_paid(row,method,item,ledger,tree,reviews,journal=None):
    if row.get('answer') or 'correct' in item:raise ValueError('Prospective receipts must be ungraded')
    paid=audit.prefix(tree,item['path'])
    acquired={(row['id'],d['path']):reviews[row['id'],d['path']] for d in item['decisions'] if d['queried']}
    bank='plain' if method=='A' else 'strong'
    for path,node in paid.items():
        if path.endswith('complete'):
            if method!='A' or journal is None:raise ValueError('Complete requires A and its raw journal')
            prefix=path.rsplit('/',1)[0] if '/' in path else ''
            payload,_=completion.pilot.request_payload(row,prefix,paid)
            key=serial.fingerprint({'endpoint':'/api/generate','payload':payload})
            expected=completion.logical_record(row,prefix,paid,journal.known[key],False)['response']
            if expected!=node:raise ValueError('Complete receipt differs from frozen request/parser')
        else:serial.validate_node(row,'plain' if path in serial.PLAIN else bank,'solver',path,node,paid,acquired)
    for (_,path),node in acquired.items():serial.validate_node(row,bank,'judge',path,node,paid,acquired)
    checked=audit.audit_costs(item,paid,acquired,ledger,method)
    return paid,acquired,checked


def decide(method,row,store,acquisition,models,b_settings,policy_lock):
    if row.get('answer'):raise ValueError('No reference labels during collection')
    bank='plain' if method=='A' else 'strong'
    acquisition.ensure(row,'plain','solver','')
    for _ in range(8):
        tree,reviews=store.view(row['id'],bank)
        try:
            with policy_lock:item,ledger=replay(method,row,tree,reviews,models,b_settings)
            break
        except serial.MissingObservation as missing:
            acquisition.ensure(row,bank,missing.kind,missing.path)
    else:raise ValueError('Finite acquisition horizon exceeded')
    paid,acquired,checked=validate_paid(row,method,item,ledger,tree,reviews,acquisition.request)
    return {'id':row['id'],'subject':row['subject'],'method':method,'item':item,
            'neural_receipts':ledger,'audit':checked,'final_response_sha256':serial.fingerprint(paid[item['path']]),
            'paid_responses':{p:serial.fingerprint(n) for p,n in paid.items()},
            'paid_reviews':{p:serial.fingerprint(n) for (_,p),n in acquired.items()}}
