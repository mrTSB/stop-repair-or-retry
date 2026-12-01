"""Per-question data for the review-gate ablations of Gia's frozen C.

For train and dev (complete response trees, offline, labels allowed): C's pre-review root
belief features, the solver's cached numeric confidence, answer validity, C's actual gate
decision, and the outcome/compute of BOTH branches of C (review forced open / forced closed;
downstream policy unchanged). For test: the same features and C's actual decision; the branch
outcomes come from the audited always-review and never-review runs (graded separately).
Also a frozen question embedding: mean-pooled backbone of C's math root observer over the
question text only.
"""
import gzip, json, os, pickle, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(os.environ['ROOT']); STUDY = Path(os.environ['STUDY']); OUT = Path(os.environ['OUT'])
sys.path.insert(0, str(ROOT / 'runs/extensions')); sys.path.insert(0, str(ROOT / 'src'))
import ablate  # reuses C, rows, contexts, cache seeding (loads Gia's frozen inputs)
from scoring import correct
core, bmh, adapter = ablate.core, ablate.bmh, ablate.adapter
C = ablate.C
R2 = ROOT / 'runs/controller-semantic-followup/round2'
REWARD = core.mentor_core.REWARD


def load_train():
    """Train trees/judges: Tanvir's strong-review training banks first (C's protocol), then the
    plain/ordinary observation files for remaining paths. No new inference."""
    rows = [json.loads(l) for l in (R2 / 'data/splits/train-questions.jsonl').read_text().splitlines()]
    ids = {r['id'] for r in rows}
    trees, judges, source = {}, {}, {}
    files = [R2 / 'mentor-strong-v3/train.jsonl', R2 / 'mentor-strong-science-expansion-v1/train.jsonl',
             R2 / 'budget-pairs/train.jsonl', R2 / 'data/train-observations.jsonl', R2 / 'data/train-late-observations.jsonl']
    for f in files:
        if not f.exists():
            print('missing bank', f, flush=True); continue
        n = 0
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if not isinstance(r, dict) or r.get('id') not in ids or 'kind' not in r or 'response' not in r: continue
            key = (r['id'], r['path'])
            if r['kind'] == 'solver' and r['path'] not in trees.setdefault(r['id'], {}):
                trees[r['id']][r['path']] = r['response']; n += 1
            elif r['kind'] == 'judge' and key not in judges:
                judges[key] = r['response']; n += 1
        print('bank', f.relative_to(R2), 'contributed', n, flush=True)
    return rows, trees, judges


def load_dev():
    """Dev: the C runtime's own dev bundle (complete C trees; reproduced C exactly in the sweep)."""
    import development_bayesian_hybrid_v3 as c_runtime
    from types import SimpleNamespace
    c_folder = R2 / 'development-bayesian-model-hybrid-v3'
    spec = c_runtime.io.read(c_folder / 'registration.json')
    with c_runtime.configured():
        bundle, _, _, record = c_runtime.original.inputs(SimpleNamespace(previous=Path(spec['previous']), output=c_folder))
    c_rows, c_trees, c_judges = bundle[0], bundle[1], bundle[2]
    labels = {json.loads(l)['id']: json.loads(l) for l in (R2 / 'data/splits/dev-questions.jsonl').read_text().splitlines()}
    rows = [{**r, 'answer': labels[r['id']]['answer'], 'question': labels[r['id']]['question']} for r in c_rows]
    return rows, c_trees, c_judges


def root_belief(row, tree):
    safe = {**row, 'answer': ''}; s = row['subject']
    expert = C.experts[s]; child = C.models[expert['model']]
    parents = list(zip(child.models, child.weights)) if isinstance(child, bmh.Planner) else [(child, 1.0)]
    masses = []
    for p, w in parents:
        base, _ = core.resolve_base(p.base, p.base_module, p.base_settings, s)
        p.prepare_observer(base.classifier)
        root = base.predicted(safe, '', core.prefix(tree, ''))
        masses.append(w * core.action_core.normalize(root @ p.transfer[s]))
    b = np.asarray(masses).sum(0); b = b / b.sum()
    return b


def features(row, tree):
    b = root_belief(row, tree)
    pc = float(b @ REWARD)
    ent = float(-(b[b > 0] * np.log(b[b > 0])).sum())
    node = tree['']
    conf = [float(x) for x in (node.get('confidence') or [])]
    if len(conf) != 13:
        conf = (conf + [0.0] * 13)[:13]
    return {'belief': b.tolist(), 'p_correct': pc, 'entropy': ent, 'valid': float(bool(node['answer'])), 'confidence': conf}


def main():
    always_model = ablate.build_variants()['always-review'][0]
    never_model = ablate.build_variants()['never-review'][0]
    models = {'C': C, 'always': always_model, 'never': never_model}
    for m in models.values():
        ablate.seed_caches(m)
    out = {}
    with ablate.collector.shared_neural_assets(models, 'cpu'):
        # embedding backbone from the math root observer
        base, _ = core.resolve_base(C.models['smooth32-review1'].base, C.models['smooth32-review1'].base_module,
                                    C.models['smooth32-review1'].base_settings, 'math')
        obs = base.classifier; obs.load()
        import torch, transformers
        found = [m for m in obs._model.modules() if isinstance(m, transformers.PreTrainedModel)]
        print('backbone candidates', [type(m).__name__ for m in found][:5], flush=True)
        backbone = found[0]
        tok = obs._tokenizer
        backbone.eval()

        def embed(texts):
            vecs = []
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], truncation=True, max_length=256, padding=True, return_tensors='pt')
                    h = backbone(**enc).last_hidden_state
                    m = enc['attention_mask'].unsqueeze(-1).float()
                    vecs.append(((h * m).sum(1) / m.sum(1)).numpy())
            return np.concatenate(vecs).tolist()

        for split in ('dev', 'train'):
            rows, trees, judges = load_dev() if split == 'dev' else load_train()
            t0 = time.time(); recs = []; skipped = 0
            for i, row in enumerate(rows):
                tree = trees.get(row['id'], {})
                try:
                    f = features(row, tree)
                    actual = ablate.make_fn(C, None)({**row, 'answer': ''}, tree, judges)
                    q = ablate.make_fn(always_model, 'always')({**row, 'answer': ''}, tree, judges)
                    n = ablate.make_fn(never_model, 'never')({**row, 'answer': ''}, tree, judges)
                except (core.action_core.MissingObservation, adapter.serial.MissingObservation, KeyError) as e:
                    if split == 'dev': raise
                    skipped += 1; continue
                rec = {'id': row['id'], 'subject': row['subject'], **f,
                       'c_queried': bool(actual['decisions'][0].get('queried')), 'c_path': actual['path'],
                       'c_correct': int(correct(tree[actual['path']], row['answer'])), 'c_compute': actual['compute'],
                       'q_correct': int(correct(tree[q['path']], row['answer'])), 'q_compute': q['compute'], 'q_path': q['path'],
                       'n_correct': int(correct(tree[n['path']], row['answer'])), 'n_compute': n['compute'], 'n_path': n['path']}
                assert rec['c_path'] == (rec['q_path'] if rec['c_queried'] else rec['n_path']), 'branch decomposition failed'
                recs.append(rec)
                if (i + 1) % 64 == 0:
                    print(f'{split}: {i+1}/{len(rows)} ({time.time()-t0:.0f}s)', flush=True)
            qtext = {r['id']: r['question'] for r in rows}
            emb = embed([qtext[r['id']] for r in recs])
            for r, e in zip(recs, emb): r['embedding'] = e
            print(split, 'kept', len(recs), 'skipped (missing branch paths)', skipped, flush=True)
            out[split] = recs
            (OUT / f'gate-{split}.json').write_text(json.dumps(recs))
            print(split, 'done', len(recs), flush=True)

        # test: features + C's actual decision (from Gia's frozen decisions); no labels touched
        store = adapter.parallel.ResponseStore(records={s: adapter.serial.strict_records(STUDY / 'collection' / f'{s}.jsonl') for s in adapter.serial.STORES})
        recs = []
        for row in ablate.rows:
            tree, _ = store.view(row['id'], 'strong')
            f = features(row, tree)
            g = ablate.gia[row['id']]['item']
            recs.append({'id': row['id'], 'subject': row['subject'], **f, 'c_queried': bool(g['decisions'][0].get('queried')),
                         'c_path': g['path'], 'c_compute': g['compute']})
        emb = embed([r['question'] for r in ablate.rows])
        for r, e in zip(recs, emb): r['embedding'] = e
        (OUT / 'gate-test.json').write_text(json.dumps(recs))
        print('test done', len(recs), flush=True)


if __name__ == '__main__':
    main()
