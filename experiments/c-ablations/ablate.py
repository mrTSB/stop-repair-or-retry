"""Component ablations of Gia's frozen held-out C (commit 8b01b80) on the 1,024 test questions.

Each variant changes exactly one component of the frozen C and is replayed through
the same paid-prefix auditor Gia's collector used (prospective_audit.replay_paid_inputs
+ heldout_adapter.validate_paid). Only solver continuations a variant needs that no
frozen policy collected are requested, from the identical frozen 4B solver digest,
prompts and parsers (Gia's Acquisition/RequestJournal). The 35B reviewer is never
called: C reviews only at the root, which was collected for all 1,024 questions.
Labels are never read here; grading is a separate script.

Variants
  full             frozen C, unchanged. Must reproduce Gia's 1,024 C decisions exactly.
  full-files       C rebuilt from the archived review1 expert files (checks the swap mechanism).
  raw-review       every review1 expert/parent replaced by its matched review0 twin (same recipe,
                   fit on train with the reviewer's reported verdict instead of the learned
                   review observer). Settings and ensemble weights unchanged.
  flat-root        C's own belief/VOI uses the base dynamics' training prior instead of the
                   learned root solver observation. The unqueried A-like fallback keeps its
                   real observations (it is A, not part of the hybrid).
  one-expert-<s>   every subject routed to subject s's expert with s's settings.
  physics-single-<m>  physics questions only: one ensemble parent alone, physics settings.
"""
import copy, hashlib, json, os, pickle, shutil, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, ExitStack
from pathlib import Path
import numpy as np

ROOT = Path(os.environ['ROOT']); STUDY = Path(os.environ['STUDY']); OUT = Path(os.environ['OUT'])
sys.path.insert(0, str(ROOT / 'runs/extensions')); sys.path.insert(0, str(ROOT / 'src'))
import heldout_adapter as adapter
import collect_current_heldout as collector
core = adapter.c_policy.core
bmh = adapter.c_policy
R2 = ROOT / 'runs/controller-semantic-followup/round2'
MAX_NEW_REQUESTS = int(os.environ.get('MAX_NEW_REQUESTS', '4000'))


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


# ---------------------------------------------------------------- inputs
freeze = collector.verify_freeze(STUDY)
C = pickle.loads((STUDY / 'frozen/C.pkl').read_bytes())
rows = [json.loads(l) for l in (STUDY / 'frozen/test-public.jsonl').read_text().splitlines()]
assert len(rows) == 1024 and not any(r.get('answer') for r in rows)
gia = {}
for rec in adapter.serial.strict_records(STUDY / 'collection/decisions.jsonl'):
    if rec['method'] == 'C':
        gia[rec['id']] = rec
assert len(gia) == 1024


def load_file(name):
    return pickle.loads((R2 / 'development-expanded-mentor-v1/models' / f'{name}.pkl').read_bytes())


# ---------------------------------------------------------------- shared store (working copies; Gia's files untouched)
STORE = OUT / 'store'; STORE.mkdir(parents=True, exist_ok=True)
for s in adapter.serial.STORES:
    if not (STORE / f'{s}.jsonl').exists():
        shutil.copy(STUDY / f'collection/{s}.jsonl', STORE / f'{s}.jsonl')
if not (STORE / 'raw-generations.jsonl').exists():
    shutil.copy(STUDY / 'collection/raw-generations.jsonl', STORE / 'raw-generations.jsonl')


def strict_tolerant(path):
    """Drop a torn final line (mirror lag after preemption), then strict-load."""
    text = Path(path).read_text()
    if text and not text.endswith('\n'):
        Path(path).write_text(text[:text.rfind('\n') + 1])
    return adapter.serial.strict_records(path)


new_requests = {'n': 0}
stop = threading.Event()
_remote = {}


def gpu_request(endpoint, payload=None):
    if stop.is_set():
        raise RuntimeError('stopped')
    if endpoint == '/api/generate':
        if payload.get('model') != 'qwen3.5:4b':
            raise RuntimeError('Refusing a non-solver request: ' + str(payload.get('model')))
        new_requests['n'] += 1
        if new_requests['n'] > MAX_NEW_REQUESTS:
            stop.set(); raise RuntimeError('MAX_NEW_REQUESTS exceeded')
    if 'r' not in _remote:
        import modal
        _remote['r'] = modal.Cls.from_name('cs238-c-ablation-gpu', 'Ollama')().request
    return _remote['r'].remote(endpoint, payload)


# ---------------------------------------------------------------- neural cache reuse
CACHE_ATTRS = {'_cache', '_dense_cache', '_model', '_tokenizer', '_recipe', '_retriever', '_backgrounds', 'device', 'load'}


def identity(obs):
    state = {k: v for k, v in vars(obs).items() if k not in CACHE_ATTRS}
    try:
        blob = pickle.dumps(state, protocol=5)
    except Exception:
        blob = ('unshareable', id(obs))  # never matches anything else: recompute on CPU
    return type(obs).__module__, type(obs).__qualname__, blob


neural = pickle.loads((STUDY / 'collection/neural-caches.pkl').read_bytes())
frozen_models = {'A': pickle.loads((STUDY / 'frozen/A.pkl').read_bytes()), 'C': C}
POOL = {}
for family, model in frozen_models.items():
    for slot, obs in adapter.observer_slots(model):
        saved = neural[family].get(slot)
        if saved is None or saved['recipe_sha256'] != sha(Path(obs.directory) / 'recipe.json'):
            continue
        entry = POOL.setdefault(identity(obs), {'cache': {}, 'dense_cache': {}})
        entry['cache'].update(saved['cache']); entry['dense_cache'].update(saved['dense_cache'] or {})


def seed_caches(model):
    hits = 0
    for _, obs in adapter.observer_slots(model):
        entry = POOL.get(identity(obs))
        if entry is None:
            continue
        if not hasattr(obs, '_cache') or obs._cache is None:
            obs._cache = {}
        obs._cache.update(entry['cache']); hits += 1
        if entry['dense_cache']:
            if getattr(obs, '_dense_cache', None) is None:
                obs._dense_cache = {}
            obs._dense_cache.update(entry['dense_cache'])
    return hits


# ---------------------------------------------------------------- variants
def routed_model(experts_models, experts):
    return bmh.RoutedPlanner(models=experts_models, experts=experts, fit_receipt=dict(C.fit_receipt))


def build_variants():
    v = {}
    v['full'] = (C, None)
    files = {n: load_file(n) for n in ('smooth32-review1', 'smooth8-review1', 'smooth32-review0', 'smooth8-review0')}
    w = list(C.models['ensemble-0.25'].weights)
    ens = lambda a, b: bmh.Planner(models=[a, b], weights=w, fit_receipt=dict(C.models['ensemble-0.25'].fit_receipt))
    v['full-files'] = (routed_model({'smooth32-review1': files['smooth32-review1'], 'smooth8-review1': files['smooth8-review1'],
                                     'ensemble-0.25': ens(files['smooth8-review1'], files['smooth32-review1'])}, copy.deepcopy(C.experts)), None)
    raw_experts = copy.deepcopy(C.experts)
    raw_experts['math']['model'] = 'smooth32-review0'; raw_experts['chemistry']['model'] = 'smooth8-review0'
    raw_experts['physics']['model'] = 'ensemble-raw'
    v['raw-review'] = (routed_model({'smooth32-review0': files['smooth32-review0'], 'smooth8-review0': files['smooth8-review0'],
                                     'ensemble-raw': ens(files['smooth8-review0'], files['smooth32-review0'])}, raw_experts), None)
    v['flat-root'] = (C, 'flat')
    forced = copy.deepcopy(C.experts)
    for t in ('math', 'chemistry'):
        forced[t]['settings'] = {**forced[t]['settings'], 'threshold': -FORCE}
    v['always-review'] = (routed_model(dict(C.models), forced), 'always')
    closed = copy.deepcopy(C.experts)
    for t in ('math', 'chemistry'):
        closed[t]['settings'] = {**closed[t]['settings'], 'threshold': FORCE}
    v['never-review'] = (routed_model(dict(C.models), closed), 'never')
    for s in ('math', 'chemistry', 'physics'):
        experts = {t: copy.deepcopy(C.experts[s]) for t in ('math', 'chemistry', 'physics')}
        v[f'one-expert-{s}'] = (routed_model(dict(C.models), experts), None)
    parents = C.models['ensemble-0.25'].models
    for i, name in enumerate(('smooth8', 'smooth32')):
        experts = copy.deepcopy(C.experts)
        experts['physics'] = {**experts['physics'], 'model': f'physics-{name}', 'policy_module': 'stronger_base_hybrid'}
        v[f'physics-single-{name}'] = (routed_model({**C.models, f'physics-{name}': parents[i]}, experts), 'physics-only')
    return v


class FlatBase:
    """Delegates to the real base; its root observation is replaced by the training prior."""
    def __init__(self, base): self._base = base
    def __getattr__(self, k): return getattr(self._base, k)
    def predicted(self, row, path, tree):
        if path == '':
            prior = np.asarray(self._base.dynamics[row['subject']].prior, dtype=float)
            real = self._base.predicted(row, path, tree)
            if prior.shape != np.shape(real): raise ValueError('prior/root shape mismatch')
            p = prior / prior.sum()
            if not tree[path]['answer']:  # same non-learned validity rule as the real observer
                p = p.copy(); p[core.action_core.CURRENT == 1] = 0.; p = p / p.sum()
            return p
        return self._base.predicted(row, path, tree)


@contextmanager
def flat_root():
    orig_resolve, orig_cont, orig_act = core.resolve_base, core.continuous.evaluate, core.action_core.evaluate
    def resolve(*a, **k):
        base, settings = orig_resolve(*a, **k)
        return FlatBase(base), settings
    unwrap = lambda b: b._base if isinstance(b, FlatBase) else b
    core.resolve_base = resolve
    core.continuous.evaluate = lambda row, tree, j, base, s, fam: orig_cont(row, tree, j, unwrap(base), s, fam)
    core.action_core.evaluate = lambda row, tree, j, base, s, fam: orig_act(row, tree, j, unwrap(base), s, fam)
    try: yield
    finally: core.resolve_base, core.continuous.evaluate, core.action_core.evaluate = orig_resolve, orig_cont, orig_act


FORCE = 1e18


@contextmanager
def always_review():
    """Open C's review gate everywhere. Math/chemistry experts get threshold -1e18 in their
    settings; the physics ensemble rejects negative thresholds, so its query value gets +1e18.
    Penalty, models, weights and planning after the review are unchanged."""
    original = bmh.query_value
    bmh.query_value = lambda dynamics, masses, penalty: original(dynamics, masses, penalty) + FORCE
    try: yield
    finally: bmh.query_value = original


@contextmanager
def never_review():
    """Close C's review gate everywhere: math/chemistry threshold +1e18; physics query value -1e18.
    Every question takes C's existing no-review (A-like) continuation."""
    original = bmh.query_value
    bmh.query_value = lambda dynamics, masses, penalty: original(dynamics, masses, penalty) - FORCE
    try: yield
    finally: bmh.query_value = original


def make_fn(model, mode):
    def fn(row, tree, reviews):
        if mode == 'flat':
            with flat_root():
                return bmh.routed(row, tree, reviews, model, {}, 'C')
        if mode == 'always':
            with always_review():
                return bmh.routed(row, tree, reviews, model, {}, 'C')
        if mode == 'never':
            with never_review():
                return bmh.routed(row, tree, reviews, model, {}, 'C')
        return bmh.routed(row, tree, reviews, model, {}, 'C')
    return fn


def close(a, b):
    if isinstance(a, float) and isinstance(b, (float, int)):
        return abs(a - b) <= 1e-9 * max(1.0, abs(b))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return a == b


def equivalent(mine, theirs):
    """Same outcome and bill as Gia's decision: exact path/actions/costs/slots/final response;
    beliefs and information values within 1e-9 (cross-platform BLAS); encoder input hashes not compared."""
    a, b = mine['item'], theirs['item']
    exact = ('path', 'compute', 'total_parameter_compute', 'solver_tokens', 'judge_tokens', 'solver_calls', 'judge_calls',
             'verifier_tokens', 'verifier_calls', 'verifier_token_slots')
    if any(a.get(k) != b.get(k) for k in exact):
        return False
    if len(a['decisions']) != len(b['decisions']):
        return False
    for x, y in zip(a['decisions'], b['decisions']):
        if set(x) != set(y) or any(not close(x[k], y[k]) for k in x):
            return False
    strip = lambda rs: [{k: v for k, v in c.items() if k != 'input_sha256'} for c in rs]
    if strip(mine['neural_receipts']) != strip(theirs['neural_receipts']):
        return False
    return mine['final_response_sha256'] == theirs['final_response_sha256']


# ---------------------------------------------------------------- run
def run_variant(name, model, mode, store, acquisition, journal, lock):
    rows_v = [r for r in rows if mode != 'physics-only' or r['subject'] == 'physics']
    path = OUT / f'decisions-{name}.jsonl'
    done = {r['id'] for r in strict_tolerant(path)} if path.exists() else set()
    fn = make_fn(model, mode)
    stream = path.open('a'); wlock = threading.Lock()

    def one(row):
        if row['id'] in done:
            return None
        acquisition.ensure(row, 'plain', 'solver', '')
        for _ in range(8):
            tree, reviews = store.view(row['id'], 'strong')
            try:
                with lock, adapter.supported_auditor():
                    item, ledger = adapter.audit.replay_paid_inputs(fn, row, tree, reviews, 'C', model)
                break
            except adapter.serial.MissingObservation as missing:
                if missing.kind != 'solver':
                    raise RuntimeError(f'{name}: variant requested a new {missing.kind} at {missing.path!r}')
                acquisition.ensure(row, 'strong', missing.kind, missing.path)
        else:
            raise ValueError('acquisition horizon exceeded')
        with lock:
            paid, acquired, checked = adapter.validate_paid(row, 'C', item, ledger, tree, reviews, journal)
        rec = {'id': row['id'], 'subject': row['subject'], 'variant': name, 'item': item, 'neural_receipts': ledger,
               'final_response_sha256': adapter.serial.fingerprint(paid[item['path']])}
        with wlock:
            stream.write(json.dumps(rec, sort_keys=True) + '\n'); stream.flush()
        return rec

    t0 = time.time(); n = 0
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(one, r) for r in rows_v]
        for f in as_completed(futures):
            f.result(); n += 1
            if n % 128 == 0:
                print(f'  {name}: {n}/{len(rows_v)} ({time.time()-t0:.0f}s, new requests so far {new_requests["n"]})', flush=True)
    stream.close()
    return {r['id']: r for r in strict_tolerant(path)}


def main():
    only = os.environ.get('VARIANTS')
    variants = build_variants()
    order = [k for k in ('full', 'full-files', 'physics-single-smooth8', 'physics-single-smooth32', 'raw-review',
                         'flat-root', 'always-review', 'never-review', 'one-expert-math', 'one-expert-chemistry', 'one-expert-physics')
             if not only or k in only.split(',')]
    records = {s: strict_tolerant(STORE / f'{s}.jsonl') for s in adapter.serial.STORES}
    raw = strict_tolerant(STORE / 'raw-generations.jsonl')
    with ExitStack() as stack:
        streams = {s: stack.enter_context((STORE / f'{s}.jsonl').open('a')) for s in adapter.serial.STORES}
        raw_stream = stack.enter_context((STORE / 'raw-generations.jsonl').open('a'))
        journal = adapter.parallel.RequestJournal(gpu_request, raw_stream, records=raw, slots=2)
        store = adapter.parallel.ResponseStore(streams, records)
        acquisition = adapter.Acquisition(store, journal)
        lock = threading.RLock()
        models = {k: variants[k][0] for k in order}
        for k, m in models.items():
            print(f'{k}: seeded {seed_caches(m)} observer caches', flush=True)
        stack.enter_context(collector.shared_neural_assets(models, 'cpu'))
        summary = {}
        for k in order:
            model, mode = variants[k]
            before = new_requests['n']; t0 = time.time()
            got = run_variant(k, model, mode, store, acquisition, journal, lock)
            entry = {'questions': len(got), 'new_solver_requests': new_requests['n'] - before, 'seconds': round(time.time() - t0)}
            if k in ('full', 'full-files'):
                diff = [q for q, r in got.items() if not equivalent(r, gia[q])]
                entry['differs_from_gia'] = len(diff)
                entry['encoder_input_hash_differences'] = sum(
                    [c.get('input_sha256') for c in r['neural_receipts']] != [c.get('input_sha256') for c in gia[q]['neural_receipts']]
                    for q, r in got.items())
                if diff or entry['new_solver_requests']:
                    print(json.dumps({k: entry, 'example': diff[:3]}), flush=True)
                    raise SystemExit(f'SANITY FAILED for {k}: {len(diff)} decisions differ, {entry["new_solver_requests"]} new requests')
            summary[k] = entry
            print(k, json.dumps(entry), flush=True)
            (OUT / 'run-summary.json').write_text(json.dumps({'variants': summary, 'total_new_solver_requests': new_requests['n']}, indent=2))
        for s in streams.values(): s.flush()
        raw_stream.flush()
    print('ALL DONE', json.dumps(summary), flush=True)


if __name__ == '__main__':
    with collector.no_reference_files():
        main()
