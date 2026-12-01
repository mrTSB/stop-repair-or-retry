"""Budget-matched review-gate ablations of frozen C, evaluated on the 1,024 test questions.

A gate only decides review vs no review; C's downstream policy is unchanged, so each test
outcome is C's audited reviewed-branch outcome (always-review run) or its no-review-branch
outcome (never-review run). Gates:
  random            review with probability r_s, C's dev review rate in subject s; 10 seeds.
  uncertainty-only  logistic regression on numeric inputs only (root-belief P(correct), its
                    entropy, the 8 belief masses, answer validity, 13 solver confidence numbers),
                    trained on train to predict 'review helps' (reviewed branch correct and
                    no-review branch wrong).
  uncertainty+question  same inputs + 32 PCA components of the frozen question embedding.
Fixed a priori: standardize, L2 logistic C=1.0, class_weight='balanced', PCA 32 fit on train.
Thresholds: per subject on dev, so each gate reviews the same fraction of dev questions as C.
"""
import gzip, json, sys
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

D = Path(sys.argv[1]); OUT = Path(sys.argv[2])
load = lambda n: json.loads(gzip.open(D / f'{n}.json.gz').read() if (D / f'{n}.json.gz').exists() else (D / f'{n}.json').read_text())
tr = load('gate-train'); dv = load('gate-dev')
te = {r['id']: r for r in load('gate-test')}
always = json.loads((D / 'always-per-question.json').read_text())['always-review']
never = json.loads((D / 'never-per-question.json').read_text())['never-review']
full = json.loads((D / 'never-per-question.json').read_text())['full']
refs = [json.loads(l) for l in (D / 'test-questions.jsonl').read_text().splitlines()]
order = [r['id'] for r in refs]; subj = {r['id']: r['subject'] for r in refs}
SUBJ = ('math', 'chemistry', 'physics')

# Sanity: C rebuilt from its own decisions and the two audited branches must equal graded C.
rebuilt = [always[q] if te[q]['c_queried'] else never[q] for q in order]
assert sum(x['correct'] for x in rebuilt) == sum(full[q]['correct'] for q in order)
assert all(abs(x['compute'] - full[q]['compute']) < 1e-6 for x, q in zip(rebuilt, order)), 'branch decomposition differs from graded C'
print('branch decomposition reproduces graded C:', sum(x['correct'] for x in rebuilt), '/1024')

rate = {s: np.mean([r['c_queried'] for r in dv if r['subject'] == s]) for s in SUBJ}
print('C dev review rates', {s: round(float(v), 3) for s, v in rate.items()},
      'C test review rates', {s: round(float(np.mean([te[q]['c_queried'] for q in order if subj[q] == s])), 3) for s in SUBJ})


def numeric(r):
    return [r['p_correct'], r['entropy'], r['valid'], *r['belief'], *r['confidence']]


y = np.array([int(r['q_correct'] == 1 and r['n_correct'] == 0) for r in tr])
print('train: review helps on', int(y.sum()), '/', len(y), '; hurts on', sum(r['q_correct'] == 0 and r['n_correct'] == 1 for r in tr))


def fit_gate(with_question):
    X = np.array([numeric(r) for r in tr]); Xd = np.array([numeric(r) for r in dv]); Xt = np.array([numeric(te[q]) for q in order])
    if with_question:
        pca = PCA(32, random_state=0).fit(np.array([r['embedding'] for r in tr]))
        X = np.hstack([X, pca.transform(np.array([r['embedding'] for r in tr]))])
        Xd = np.hstack([Xd, pca.transform(np.array([r['embedding'] for r in dv]))])
        Xt = np.hstack([Xt, pca.transform(np.array([te[q]['embedding'] for q in order]))])
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000).fit(sc.transform(X), y)
    sd, st = clf.predict_proba(sc.transform(Xd))[:, 1], clf.predict_proba(sc.transform(Xt))[:, 1]
    thr = {}
    for s in SUBJ:
        v = np.sort(sd[[i for i, r in enumerate(dv) if r['subject'] == s]])[::-1]
        k = int(round(rate[s] * len(v)))
        thr[s] = (v[k - 1] + v[k]) / 2 if 0 < k < len(v) else (-np.inf if k >= len(v) else np.inf)
    # dev sanity: budget matched, and dev accuracy of the gate
    dev_q = [sd[i] > thr[r['subject']] for i, r in enumerate(dv)]
    dev_acc = sum((r['q_correct'] if g else r['n_correct']) for r, g in zip(dv, dev_q))
    return [bool(st[i] > thr[subj[q]]) for i, q in enumerate(order)], {'dev_review_rate': float(np.mean(dev_q)), 'dev_correct': int(dev_acc)}


rng = np.random.default_rng(2026112701)
groups = [[i for i, q in enumerate(order) if subj[q] == s] for s in SUBJ]
draws = np.concatenate([rng.choice(g, (5000, len(g)), replace=True) for g in groups], axis=1)
cvec = np.array([full[q]['correct'] for q in order]); cw = np.array([full[q]['compute'] for q in order])


def evaluate(gate):
    items = [always[q] if g else never[q] for q, g in zip(order, gate)]
    a = np.array([x['correct'] for x in items]); w = np.array([x['compute'] for x in items])
    d = (a - cvec)[draws].mean(1)
    by = {s: int(sum(a[i] for i in groups[k])) for k, s in enumerate(SUBJ)}
    return {'correct': int(a.sum()), 'accuracy': float(a.mean()), 'mean_compute': float(w.mean()), 'review_rate': float(np.mean(gate)),
            'compute_change_fraction': float(w.mean() / cw.mean() - 1), 'accuracy_difference': float((a - cvec).mean()),
            'ci95': np.quantile(d, [.025, .975]).tolist(), 'variant_only_correct': int(((a == 1) & (cvec == 0)).sum()),
            'full_only_correct': int(((a == 0) & (cvec == 1)).sum()), 'by_subject': by}


res = {'c_dev_review_rate': {s: float(v) for s, v in rate.items()}}
res['current-C'] = evaluate([te[q]['c_queried'] for q in order])
res['never-review'] = evaluate([False] * 1024)
res['always-review'] = evaluate([True] * 1024)
seeds = []
for seed in range(10):
    g = np.random.default_rng(seed)
    seeds.append(evaluate([bool(g.random() < rate[subj[q]]) for q in order]))
res['random-seeds'] = seeds
res['random'] = {k: float(np.mean([s[k] for s in seeds])) for k in ('correct', 'accuracy', 'mean_compute', 'review_rate', 'compute_change_fraction', 'accuracy_difference')}
res['random'].update({'correct_min': min(s['correct'] for s in seeds), 'correct_max': max(s['correct'] for s in seeds),
                      'correct_sd': float(np.std([s['correct'] for s in seeds])),
                      'by_subject': {s: float(np.mean([x['by_subject'][s] for x in seeds])) for s in SUBJ},
                      'variant_only_correct': float(np.mean([s['variant_only_correct'] for s in seeds])),
                      'full_only_correct': float(np.mean([s['full_only_correct'] for s in seeds]))})
for name, wq in (('uncertainty-only', False), ('uncertainty+question', True)):
    gate, dev = fit_gate(wq)
    res[name] = {**evaluate(gate), 'dev': dev}
(OUT / 'gate-results.json').write_text(json.dumps(res, indent=2))
for k in ('current-C', 'never-review', 'always-review', 'random', 'uncertainty-only', 'uncertainty+question'):
    r = res[k]
    ci = f"[{r['ci95'][0]*100:+.2f},{r['ci95'][1]*100:+.2f}]" if 'ci95' in r else f"(seeds {r['correct_min']}-{r['correct_max']})"
    print(f"{k:22s} {r['correct']:7.1f} {r['accuracy']:.2%} compute {r['mean_compute']:7.1f} review {r['review_rate']:.2f} "
          f"d {r['accuracy_difference']*100:+.2f}pp {ci} {r.get('dev', '')}")
