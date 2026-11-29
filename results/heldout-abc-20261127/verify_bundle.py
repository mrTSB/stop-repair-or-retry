"""Verify published evidence without executing pickles or contacting inference services."""
import hashlib, json, tarfile
from pathlib import Path
from collections import Counter

BASE = Path(__file__).resolve().parent
sha = lambda data: hashlib.sha256(data).hexdigest()
def read_json(path):
    return json.loads((BASE / path).read_bytes())

manifest = read_json('archive-manifest.json')
assert sha((BASE / manifest['archive']).read_bytes()) == manifest['archive_sha256']
files = {}
with tarfile.open(BASE / manifest['archive'], 'r:gz') as archive:
    for member in archive:
        assert member.isfile(), member.name
        prefix = 'heldout-test-20261127/'
        assert member.name.startswith(prefix) and '..' not in Path(member.name).parts
        name = member.name[len(prefix):]
        assert name not in files
        data = archive.extractfile(member).read()
        expected = manifest['members'][name]
        assert len(data) == expected['bytes'] and sha(data) == expected['sha256'], name
        files[name] = data
assert set(files) == set(manifest['members'])
obj = lambda name: json.loads(files[name])
complete = obj('collection/complete.json')
assert complete['passed'] and complete['full_paid_prefix_replay_passed']
assert complete['questions'] == 1024 and complete['policy_outcomes'] == 3072
for name, digest in complete['digests'].items():
    assert sha(files['collection/' + name]) == digest, name
assert sha(files['freeze.json']) == complete['freeze_sha256']
assert sha(files['collection/registration.json']) == complete['registration_sha256']
for name, digest in obj('freeze.json')['frozen_files'].items():
    assert sha(files['frozen/' + name]) == digest
for name in ('budget-amendment.json','transport-resume.json','runtime-resume.json','final-transport-resume.json'):
    for filename, receipt in obj(name)['preserved_receipts'].items():
        assert sha(files['collection/' + filename][:receipt['bytes']]) == receipt['sha256']
assert obj('input-integrity-after.json')['passed']
assert not obj('input-integrity-after.json')['mismatches']
for name in ('adapter-development-audit.json','acquisition-development-audit.json','neural-smoke.json'):
    assert obj(name)['passed']
reference_bytes = (BASE / 'data/test-questions.jsonl').read_bytes()
assert sha(reference_bytes) == obj('protocol.json')['reserved_reference_sha256']
references = [json.loads(line) for line in reference_bytes.splitlines()]
public = [json.loads(line) for line in (BASE / 'data/test-public.jsonl').read_bytes().splitlines()]
assert (BASE / 'data/test-public.jsonl').read_bytes() == files['frozen/test-public.jsonl']
assert len(references) == len(public) == len({r['id'] for r in references}) == 1024
assert Counter(r['subject'] for r in references) == {'math':512,'chemistry':256,'physics':256}
assert all(not r.get('answer') for r in public)
assert [{k:r[k] for k in ('id','question','domain','subject')} for r in references] == [{k:r[k] for k in ('id','question','domain','subject')} for r in public]
summary, outcomes = read_json('graded/summary.json'), read_json('graded/per-question.json')
graded = read_json('graded/complete.json')
assert graded['passed'] and summary['excluded_questions'] == 0
assert sha((BASE/'graded/summary.json').read_bytes()) == graded['summary_sha256']
assert sha((BASE/'graded/per-question.json').read_bytes()) == graded['per_question_sha256']
for path in (BASE/'graded').iterdir():
    assert path.read_bytes() == files['graded/' + path.name], path.name
for method in ('A','B','C'):
    rows=outcomes[method]; metrics=summary['methods'][method]
    assert len(rows)==len({r['id'] for r in rows})==1024
    assert {r['id'] for r in rows}=={r['id'] for r in references}
    assert sum(r['correct'] for r in rows)==metrics['correct']
    assert metrics['accuracy']==metrics['correct']/1024
    assert abs(sum(r['compute'] for r in rows)/1024-metrics['mean_compute'])<1e-8
print(json.dumps({'passed':True,'archive_files':len(files),'test_questions':1024,'policy_outcomes':3072,'excluded_questions':0,'method_correct':{m:summary['methods'][m]['correct'] for m in ('A','B','C')}},indent=2))
