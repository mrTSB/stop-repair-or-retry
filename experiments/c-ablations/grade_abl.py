"""Grade C ablations on the 1,024 held-out questions, after all decisions exist.

Uses Gia's scoring (scoring.correct on the final paid response), the protocol-checked
reference file, Wilson CIs, and her 5,000-draw subject-stratified paired bootstrap
(seed 2026112701) for each variant minus full C, on the same questions.
"""
import json, math, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(os.environ['ROOT']); STUDY = Path(os.environ['STUDY']); OUT = Path(os.environ['OUT'])
RUN = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / 'runs/extensions')); sys.path.insert(0, str(ROOT / 'src'))
import heldout_adapter as adapter
from collect_current_heldout import sha
from scoring import correct

protocol = json.loads((STUDY / 'protocol.json').read_text())
refs_path = ROOT / 'runs/controller-semantic-followup/round2/data/splits/test-questions.jsonl'
assert sha(refs_path) == protocol['reserved_reference_sha256'], 'reference file changed'
refs = [json.loads(l) for l in refs_path.read_text().splitlines()]
answer = {r['id']: r['answer'] for r in refs}
subject = {r['id']: r['subject'] for r in refs}
order = [r['id'] for r in refs]

store = adapter.parallel.ResponseStore(records={s: adapter.serial.strict_records(RUN / 'store' / f'{s}.jsonl') for s in adapter.serial.STORES})
variants = {}
for f in sorted(RUN.glob('decisions-*.jsonl')):
    name = f.stem[len('decisions-'):]
    recs = {json.loads(l)['id']: json.loads(l) for l in f.read_text().splitlines() if l.strip()}
    out = {}
    for q, r in recs.items():
        tree, _ = store.view(q, 'strong')
        node = tree[r['item']['path']]
        assert adapter.serial.fingerprint(node) == r['final_response_sha256']
        out[q] = {'correct': int(correct(node, answer[q])), 'compute': r['item']['compute'],
                  'reviewed': int(r['item'].get('judge_calls', 0) > 0), 'path': r['item']['path']}
    variants[name] = out

# Gia's published per-question C must match our full-C grading.
pub = json.loads((STUDY / 'graded/per-question.json').read_text())
pub_c = {r['id']: r['correct'] for r in pub['C']}
mismatch = [q for q in order if pub_c[q] != variants['full'][q]['correct']]
assert not mismatch, f'full C grading differs from Gia on {len(mismatch)} questions'
print('full C grading matches Gia per question:', sum(pub_c.values()), '/ 1024')


def wilson(k, n, z=1.959963984540054):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [c - h, c + h]


def metrics(ids, v):
    k = sum(v[q]['correct'] for q in ids); n = len(ids)
    return {'n': n, 'correct': k, 'accuracy': k / n, 'wilson95': wilson(k, n),
            'mean_compute': float(np.mean([v[q]['compute'] for q in ids])),
            'review_rate': float(np.mean([v[q]['reviewed'] for q in ids]))}


rng = np.random.default_rng(2026112701)
groups = [[i for i, q in enumerate(order) if subject[q] == s] for s in ('math', 'chemistry', 'physics')]
draws = np.concatenate([rng.choice(g, (5000, len(g)), replace=True) for g in groups], axis=1)
phys_idx = [i for i, q in enumerate(order) if subject[q] == 'physics']
rng2 = np.random.default_rng(2026112701)
phys_draws = rng2.choice(len(phys_idx), (5000, len(phys_idx)), replace=True)

full = variants['full']
summary = {'reference_sha256_matches_protocol': True, 'variants': {}}
for name, v in variants.items():
    ids = [q for q in order if q in v]
    entry = {'overall': metrics(ids, v), 'by_subject': {s: metrics([q for q in ids if subject[q] == s], v)
                                                         for s in ('math', 'chemistry', 'physics') if any(subject[q] == s for q in ids)}}
    if len(ids) == 1024:
        a = np.array([v[q]['correct'] for q in order]); b = np.array([full[q]['correct'] for q in order])
        wa = np.array([v[q]['compute'] for q in order]); wb = np.array([full[q]['compute'] for q in order])
        d = (a - b)[draws].mean(1)
        entry['minus_full_C'] = {'accuracy_difference': float((a - b).mean()), 'ci95': np.quantile(d, [.025, .975]).tolist(),
                                 'variant_only_correct': int(((a == 1) & (b == 0)).sum()), 'full_only_correct': int(((a == 0) & (b == 1)).sum()),
                                 'compute_change_fraction': float(wa.mean() / wb.mean() - 1)}
    else:  # physics-only variants
        a = np.array([v[order[i]]['correct'] for i in phys_idx]); b = np.array([full[order[i]]['correct'] for i in phys_idx])
        wa = np.array([v[order[i]]['compute'] for i in phys_idx]); wb = np.array([full[order[i]]['compute'] for i in phys_idx])
        d = (a - b)[phys_draws].mean(1)
        entry['minus_full_C_physics'] = {'accuracy_difference': float((a - b).mean()), 'ci95': np.quantile(d, [.025, .975]).tolist(),
                                         'variant_only_correct': int(((a == 1) & (b == 0)).sum()), 'full_only_correct': int(((a == 0) & (b == 1)).sum()),
                                         'compute_change_fraction': float(wa.mean() / wb.mean() - 1)}
    summary['variants'][name] = entry

(OUT / 'ablation-summary.json').write_text(json.dumps(summary, indent=2))
(OUT / 'ablation-per-question.json').write_text(json.dumps(variants))
print(f"{'variant':26s} {'n':>5s} {'correct':>8s} {'acc':>7s} {'compute':>9s} {'review':>7s}  vs full C")
for name, e in summary['variants'].items():
    o = e['overall']; c = e.get('minus_full_C') or e.get('minus_full_C_physics')
    print(f"{name:26s} {o['n']:5d} {o['correct']:8d} {o['accuracy']:7.2%} {o['mean_compute']:9.1f} {o['review_rate']:7.2f}  "
          f"{c['accuracy_difference']*100:+.2f}pp [{c['ci95'][0]*100:+.2f},{c['ci95'][1]*100:+.2f}] +{c['variant_only_correct']}/-{c['full_only_correct']} compute {c['compute_change_fraction']:+.1%}")
for name, e in summary['variants'].items():
    print(name, {s: (m['correct'], m['n'], round(m['mean_compute'])) for s, m in e['by_subject'].items()})
