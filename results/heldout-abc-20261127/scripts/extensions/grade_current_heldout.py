"""One-time reference access after all3072 frozen decisions and audits finish."""
import json,sys,time,math
from pathlib import Path
import numpy as np
import heldout_adapter as adapter
from collect_current_heldout import sha,verify_freeze
from scoring import correct

def metrics(items):
 n=len(items);k=sum(x['correct'] for x in items);p=k/n;z=1.959963984540054
 center=(p+z*z/(2*n))/(1+z*z/n);half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
 result={'questions':n,'correct':k,'accuracy':p,'accuracy_wilson_ci95':[center-half,center+half]}
 for field in ('compute','total_parameter_compute','solver_tokens','judge_tokens','solver_calls','judge_calls','verifier_tokens','verifier_calls'):
  result['mean_'+field]=float(np.mean([x.get(field,0) for x in items]))
 result['questions_with_review']=sum(x['judge_calls']>0 for x in items)
 return result

def run(base):
 base=Path(base);verify_freeze(base);folder=base/'collection'
 complete=json.loads((folder/'complete.json').read_text())
 if not complete['passed'] or not complete['ungraded'] or complete['questions']!=1024 or complete['policy_outcomes']!=3072 or not complete['full_paid_prefix_replay_passed']:raise ValueError('Complete blind full-panel replay required')
 if complete['freeze_sha256']!=sha(base/'freeze.json') or complete['registration_sha256']!=sha(folder/'registration.json'):raise ValueError('Freeze changed')
 for name,digest in complete['digests'].items():
  if sha(folder/name)!=digest:raise ValueError('Postcompletion evidence changed: '+name)
 protocol=json.loads((base/'protocol.json').read_text())
 for filename,digest in protocol['sealed_code'].items():
  if sha(filename)!=digest:raise ValueError('Prespecified source changed: '+filename)
 public=[json.loads(l) for l in (base/'frozen/test-public.jsonl').read_text().splitlines()]
 records=adapter.serial.strict_records(folder/'decisions.jsonl');known={(r['id'],r['method']):r for r in records}
 if len(records)!=3072 or set(known)!={(r['id'],m) for r in public for m in ('A','B','C')}:raise ValueError('Incomplete panel')
 store=adapter.parallel.ResponseStore(records={s:adapter.serial.strict_records(folder/(s+'.jsonl')) for s in adapter.serial.STORES})
 for row in public:
  for m in ('A','B','C'):
   r=known[row['id'],m];tree,reviews=store.view(row['id'],'plain' if m=='A' else 'strong')
   if 'correct' in r['item'] or r['subject']!=row['subject']:raise ValueError('Invalid blind decision')
   if adapter.serial.fingerprint(tree[r['item']['path']])!=r['final_response_sha256']:raise ValueError('Final response changed')
   adapter.audit.audit_costs(r['item'],adapter.audit.prefix(tree,r['item']['path']),{(row['id'],d['path']):reviews[row['id'],d['path']] for d in r['item']['decisions'] if d['queried']},r['neural_receipts'],m)
 destination=base/'graded';destination.mkdir(exist_ok=False)
 (destination/'opening.json').write_text(json.dumps({'opened_unix':time.time(),'complete_sha256':sha(folder/'complete.json'),'all3072_blind_decisions_precede_reference_access':True,'protocol_sha256':sha(base/'protocol.json')},indent=2))
 # Only now decode the reserved references. Selection and collection have ended.
 references=adapter.ROOT/'runs/controller-semantic-followup/round2/data/splits/test-questions.jsonl'
 if sha(references)!=protocol['reserved_reference_sha256']:raise ValueError('Reference input changed')
 rows=[json.loads(l) for l in references.read_text().splitlines()]
 if [{k:r[k] for k in ('id','question','domain','subject')} for r in rows]!=[{k:r[k] for k in ('id','question','domain','subject')} for r in public]:raise ValueError('Reference/public panel mismatch')
 results={m:[] for m in ('A','B','C')}
 for row in rows:
  for m in results:
   r=known[row['id'],m];tree,_=store.view(row['id'],'plain' if m=='A' else 'strong')
   results[m].append({**r['item'],'id':row['id'],'subject':row['subject'],'method':m,'correct':int(correct(tree[r['item']['path']],row['answer']))})
 summary={'questions':1024,'policy_outcomes':3072,'excluded_questions':0,'frozen_before_test_inference':True,'methods':{m:metrics(items) for m,items in results.items()},'by_subject':{s:{m:metrics([r for r in items if r['subject']==s]) for m,items in results.items()} for s in ('math','chemistry','physics')},'freshness':'Reserved from current training and development; exact overlap checked against earlier local evaluation. Semantic duplication and pretraining exposure are not measured.','compute_definition':'(4*solver_tokens + 3*reviewer_tokens + measured_encoder_parameter_token_work)/3.09; total_parameter_compute substitutes35 for reviewer3. Per-policy bills retain shared requests; physical paid requests are deduplicated.'}
 rng=np.random.default_rng(2026112701);groups=[[i for i,r in enumerate(rows) if r['subject']==s] for s in ('math','chemistry','physics')]
 draws=np.concatenate([rng.choice(g,(5000,len(g)),replace=True) for g in groups],axis=1)
 summary['paired_comparisons']={}
 for left,right in [('B','A'),('C','A'),('C','B')]:
  a=np.array([r['correct'] for r in results[left]]);b=np.array([r['correct'] for r in results[right]])
  work_a=np.array([r['compute'] for r in results[left]]);work_b=np.array([r['compute'] for r in results[right]])
  summary['paired_comparisons'][left+' minus '+right]={'accuracy_difference':float((a-b).mean()),'accuracy_difference_ci95':np.quantile((a-b)[draws].mean(1),[.025,.975]).tolist(),'left_only_correct':int(((a==1)&(b==0)).sum()),'right_only_correct':int(((a==0)&(b==1)).sum()),'compute_saved_fraction':float(1-work_a.mean()/work_b.mean()),'compute_saved_fraction_ci95':np.quantile(1-work_a[draws].mean(1)/work_b[draws].mean(1),[.025,.975]).tolist()}
 summary['bootstrap']='5000 paired question draws stratified by subject, fixed seed2026112701; one generation per request, no refit or regeneration uncertainty.'
 (destination/'summary.json').write_text(json.dumps(summary,indent=2));(destination/'per-question.json').write_text(json.dumps(results,indent=2))
 (destination/'complete.json').write_text(json.dumps({'passed':True,'questions':1024,'policy_outcomes':3072,'summary_sha256':sha(destination/'summary.json'),'per_question_sha256':sha(destination/'per-question.json')},indent=2))
 print(json.dumps(summary,indent=2))
if __name__=='__main__':run(sys.argv[1])
