"""Measured run for the telecom order diagnosis paper (v2).

    python run.py dev    # grid-search DEP parameters on dev seeds -> data/selected_params.json
    python run.py test   # freeze hashes, run every arm once on test seeds -> data/*

Throwaway Typesense 30.2 container (port 8132), no ISP production collection, no model API.
Every number written to data/ is computed from arm outputs against generator ground truth.
"""
from __future__ import annotations
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import hashlib, itertools, json, math, platform, re, subprocess, sys, tempfile, time, urllib.parse, urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate as G  # noqa: E402

D = G.D
OUT = HERE / 'data'
OUT.mkdir(exist_ok=True)
PORT, KEY, NAME = 8132, 'tod-v2', 'tod-v2-typesense'
IMAGE = 'typesense/typesense:30.2'
FX = D['tuning']['fixed']
RRF_K, (W_LEX, W_SEM) = FX['rrf_k'], FX['rrf_weights']
K_PRED, K_DEP, K_POOL = FX['k_predict'], FX['dep_candidates'], 50
LABELS = G.origin_labels()
ORIGINS = sorted({o for o, _ in LABELS})
ARMS = ['KW', 'SEM', 'HYB', 'DEP', 'GRAPH', 'TS_LEX', 'DEP_noT', 'DEP_noProp', 'DEP_oracle']


# ---------------------------------------------------------------- Typesense
def ts(method, path, body=None, raw=False):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(f'http://localhost:{PORT}{path}', method=method, data=data,
                                 headers={'X-TYPESENSE-API-KEY': KEY, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=60) as r:
        out = r.read()
    return out if raw else json.loads(out)


def start_typesense():
    subprocess.run(['docker', 'rm', '-f', NAME], capture_output=True)
    data_dir = tempfile.mkdtemp(prefix='tod-v2-ts-')
    subprocess.run(['docker', 'run', '-d', '--rm', '--name', NAME, '-p', f'{PORT}:8108', '-v', f'{data_dir}:/data',
                    IMAGE, '--data-dir', '/data', f'--api-key={KEY}'], check=True, capture_output=True)
    for _ in range(90):
        try:
            if ts('GET', '/health').get('ok'):
                return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError('typesense did not become healthy')


def stop_typesense():
    subprocess.run(['docker', 'rm', '-f', NAME], capture_output=True)


def index_history(name, docs, vecs):
    try:
        ts('DELETE', f'/collections/{name}')
    except Exception:
        pass
    ts('POST', '/collections', {'name': name, 'fields': [
        {'name': 'text', 'type': 'string'}, {'name': 'origin', 'type': 'string'},
        {'name': 'category', 'type': 'string'}, {'name': 'segment', 'type': 'string'},
        {'name': 'emb', 'type': 'float[]', 'num_dim': int(vecs.shape[1])}]})
    nd = '\n'.join(json.dumps({'id': d['id'], 'text': d['text'], 'origin': d['origin'], 'category': d['category'],
                               'segment': d['segment'], 'emb': [float(x) for x in v]}) for d, v in zip(docs, vecs))
    res = ts('POST', f'/collections/{name}/documents/import?action=create', nd.encode(), raw=True).decode()
    bad = [l for l in res.splitlines() if '"success":true' not in l]
    assert not bad, bad[:2]


def ts_vector(name, qv, k=K_POOL):
    vq = 'emb:([' + ','.join(f'{x:.7f}' for x in qv) + f'], k:{k}, flat_search_cutoff:5000)'
    r = ts('POST', '/multi_search', {'searches': [{'collection': name, 'q': '*', 'vector_query': vq,
                                                   'per_page': k, 'include_fields': 'id'}]})
    return [h['document']['id'] for h in r['results'][0]['hits']]


def ts_lexical(name, q, k=K_POOL):
    r = ts('POST', '/multi_search', {'searches': [{'collection': name, 'q': q, 'query_by': 'text', 'per_page': k,
                                                   'include_fields': 'id', 'num_typos': 0, 'prefix': 'false'}]})
    return [h['document']['id'] for h in r['results'][0]['hits']]


# ---------------------------------------------------------------- BM25 / embeddings
TOK = re.compile(r'[a-z0-9]+(?:-[a-z0-9]+)*')


def tokens(s):
    return TOK.findall(s.lower())


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.docs = [Counter(tokens(t)) for t in texts]
        self.len = np.array([sum(d.values()) for d in self.docs], float)
        self.avg, self.k1, self.b, n = self.len.mean(), k1, b, len(texts)
        df = Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def rank(self, q, k=K_POOL):
        qt = tokens(q)
        s = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            s[i] = sum(self.idf[w] * d[w] * (self.k1 + 1) / (d[w] + norm) for w in qt if w in d)
        order = sorted(range(len(s)), key=lambda i: (-s[i], i))
        return [i for i in order[:k] if s[i] > 0]


_MODEL = None


def embed(texts):
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
    return np.asarray(_MODEL.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False))


# ---------------------------------------------------------------- arms
def rank_scores(ids):
    return {d: 1.0 / (RRF_K + r + 1) for r, d in enumerate(ids)}


def fuse(lex, sem):
    s = defaultdict(float)
    for r, d in enumerate(lex):
        s[d] += W_LEX / (RRF_K + r + 1)
    for r, d in enumerate(sem):
        s[d] += W_SEM / (RRF_K + r + 1)
    return sorted(s, key=lambda d: (-s[d], d)), dict(s)


def label_scores(order, scores, meta, k):
    ls = defaultdict(float)
    for d in order[:k]:
        ls[(meta[d]['origin'], meta[d]['category'])] += scores[d]
    return ls


def retrieval_prediction(order, scores, meta):
    ls = label_scores(order, scores, meta, K_PRED)
    comp = defaultdict(float)
    for (o, _), v in label_scores(order, scores, meta, K_POOL).items():
        comp[o] += v
    ranked = sorted(comp, key=lambda o: (-comp[o], o))
    if ls:
        (po, pc) = max(ls, key=lambda l: (ls[l], l))
    else:
        po, pc = None, None
    return po, pc, ranked, order


def case_graph(case, oracle=False):
    g = {k: set(v) for k, v in G.graph(case['segment']).items()}
    if case['stale_graph'] and not oracle:
        a, b = case['stale_edge']
        g[a].discard(b)
    return g


def dependency_prediction(case, order, scores, meta, prior, p, oracle=False, use_retrieval=True):
    lam, g_off, b_t = p['lambda'], p['gamma_off'], p['beta_t']
    g_late = FX['gamma_late'] if b_t > 0 or not p.get('no_temporal') else 1.0
    if p.get('no_temporal'):
        b_t, g_late = 0.0, 1.0
    g = case_graph(case, oracle)
    ls = label_scores(order, scores, meta, K_DEP)
    comp = defaultdict(float)
    for (o, _), v in ls.items():
        comp[o] += v
    tot = sum(comp.values())
    nodes = set(g) | set(ORIGINS)
    seed = defaultdict(float)
    mix = FX['seed_mix'] if use_retrieval else 0.0
    if tot > 0:
        for o, v in comp.items():
            seed[o] += mix * v / tot
    seed[case['symptom_component']] += 1.0 - mix
    ts_sym = case['symptom_time']
    pre = {e['component'] for e in case['events'] if e['time'] < ts_sym}
    post_only = {e['component'] for e in case['events']} - pre
    w = lambda i: 1.0 + (1.0 if i in pre else 0.0)
    dependents = defaultdict(list)
    for j, deps in g.items():
        for i in deps:
            dependents[i].append(j)
    R = {i: seed[i] for i in nodes}
    for _ in range(D['eq2']['iterations']):
        R = {i: (1 - lam) * seed[i] + lam * sum(w(i) * R[j] / sum(w(k) for k in g[j]) for j in dependents[i])
             for i in nodes}
    up = G.upstream_closure(g, case['symptom_component'])
    final = {}
    for o in ORIGINS:
        f = R.get(o, 0.0) * (1.0 if (o in g and o in up) else g_off)
        if o in pre:
            f *= 1 + b_t
        elif o in post_only:
            f *= g_late
        final[o] = f
    ranked = sorted(ORIGINS, key=lambda o: (-final[o], -comp.get(o, 0.0), o))
    po = ranked[0]
    cands = {c: v for (o, c), v in ls.items() if o == po}
    pc = max(cands, key=lambda c: (cands[c], c)) if cands else prior.get(po)
    pos = {o: r for r, o in enumerate(ranked)}
    doc_order = sorted(order, key=lambda d: (pos[meta[d]['origin']], -scores[d], d))
    return po, pc, ranked, doc_order


# ---------------------------------------------------------------- one round
def run_round(seed, params, arms=ARMS):
    cases, hist = G.make_cases(seed), G.make_history(seed)
    meta = {h['id']: h for h in hist}
    ids = [h['id'] for h in hist]
    prior_c = defaultdict(Counter)
    for h in hist:
        prior_c[h['origin']][h['category']] += 1
    prior = {o: c.most_common(1)[0][0] for o, c in prior_c.items()}
    bm = BM25([h['text'] for h in hist])
    name = f'hist_{seed}'
    index_history(name, hist, embed([h['text'] for h in hist]))
    qtexts = [' '.join(e['text'] for e in c['events']) for c in cases]
    qvecs = embed(qtexts)
    rows = []
    for c, q, qv in zip(cases, qtexts, qvecs):
        lex = [ids[i] for i in bm.rank(q)]
        sem = ts_vector(name, qv)
        hyb, hs = fuse(lex, sem)
        out = {}
        for arm in arms:
            if arm == 'KW':
                r = retrieval_prediction(lex, rank_scores(lex), meta)
            elif arm == 'SEM':
                r = retrieval_prediction(sem, rank_scores(sem), meta)
            elif arm == 'HYB':
                r = retrieval_prediction(hyb, hs, meta)
            elif arm == 'TS_LEX':
                sym = next(e['text'] for e in c['events'] if e['component'] == c['symptom_component'] and e['time'] == c['symptom_time'])
                tl = ts_lexical(name, sym)
                r = retrieval_prediction(tl, rank_scores(tl), meta)
            elif arm == 'GRAPH':
                r = dependency_prediction(c, hyb, hs, meta, prior, params, use_retrieval=False)
                r = (r[0], prior.get(r[0]), r[2], None)
            else:
                p = dict(params)
                if arm == 'DEP_noT':
                    p['no_temporal'] = True
                if arm == 'DEP_noProp':
                    p['lambda'] = 0.0
                r = dependency_prediction(c, hyb, hs, meta, prior, p, oracle=(arm == 'DEP_oracle'))
            out[arm] = score(c, *r, meta)
        t = c['truth']
        rows.append({'round': seed, 'case_id': c['case_id'], 'category': t['category'], 'origin': t['origin'],
                     'symptom_hops': t['symptom_hops'], 'origin_visible': t['origin_visible'],
                     'stale_graph': c['stale_graph'], 'segment': c['segment'], 'arms': out})
    ts('DELETE', f'/collections/{name}')
    return cases, rows


def score(case, po, pc, ranked, doc_order, meta):
    t = case['truth']
    rr = 0.0
    if t['origin'] in ranked:
        rr = 1.0 / (ranked.index(t['origin']) + 1)
    first = None
    if doc_order is not None:
        first = next((i + 1 for i, d in enumerate(doc_order[:K_POOL]) if meta[d]['origin'] == t['origin']), K_POOL + 1)
    return {'pred_origin': po, 'pred_category': pc, 'cat_ok': pc == t['category'], 'origin_ok': po == t['origin'],
            'joint_ok': po == t['origin'] and pc == t['category'], 'rr': rr,
            'cov10': None if first is None else first <= 10, 'first_support': first}


# ---------------------------------------------------------------- statistics
def summarize(rows, arms, rng_seed=D['seeds']['bootstrap'], B=2000):
    rng = np.random.default_rng(rng_seed)
    n = len(rows)
    idx = rng.integers(0, n, size=(B, n))
    out = {}
    for a in arms:
        m = {}
        for key in ['cat_ok', 'origin_ok', 'joint_ok', 'rr', 'cov10', 'first_support']:
            vals = [r['arms'][a][key] for r in rows]
            if any(v is None for v in vals):
                continue
            x = np.array(vals, float)
            bs = x[idx].mean(axis=1)
            m[key] = {'mean': float(x.mean()), 'ci95': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
            if key in ('cat_ok', 'origin_ok', 'joint_ok', 'cov10'):
                m[key]['count'] = int(x.sum())
        out[a] = m
    return out


def mcnemar(rows, a, b, key='joint_ok'):
    from scipy.stats import binomtest
    n01 = sum(1 for r in rows if not r['arms'][a][key] and r['arms'][b][key])
    n10 = sum(1 for r in rows if r['arms'][a][key] and not r['arms'][b][key])
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {'a': a, 'b': b, 'b_only': n01, 'a_only': n10, 'p': float(p)}


def holm(tests):
    order = sorted(range(len(tests)), key=lambda i: tests[i]['p'])
    m, run = len(tests), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * tests[i]['p']))
        tests[i]['p_holm'] = run
    return tests


def breakdown(rows, arms, field):
    groups = defaultdict(list)
    for r in rows:
        groups[str(r[field])].append(r)
    return {g: {'n': len(rs), **{a: {k: sum(r['arms'][a][k] for r in rs) for k in ('cat_ok', 'origin_ok', 'joint_ok')}
                                 for a in arms}} for g, rs in sorted(groups.items())}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- modes
def dev():
    grid = D['tuning']['grid']
    start_typesense()
    try:
        cache = {}
        for s in D['seeds']['dev']:
            cases, hist = G.make_cases(s), G.make_history(s)
            meta = {h['id']: h for h in hist}
            ids = [h['id'] for h in hist]
            prior_c = defaultdict(Counter)
            for h in hist:
                prior_c[h['origin']][h['category']] += 1
            prior = {o: c.most_common(1)[0][0] for o, c in prior_c.items()}
            bm = BM25([h['text'] for h in hist])
            name = f'dev_{s}'
            index_history(name, hist, embed([h['text'] for h in hist]))
            qt = [' '.join(e['text'] for e in c['events']) for c in cases]
            qv = embed(qt)
            per = []
            for c, q, v in zip(cases, qt, qv):
                lex = [ids[i] for i in bm.rank(q)]
                hyb, hs = fuse(lex, ts_vector(name, v))
                per.append((c, hyb, hs))
            cache[s] = (per, meta, prior)
            ts('DELETE', f'/collections/{name}')
    finally:
        stop_typesense()
    results = []
    for lam, go, bt in itertools.product(grid['lambda'], grid['gamma_off'], grid['beta_t']):
        p = {'lambda': lam, 'gamma_off': go, 'beta_t': bt}
        ok = n = 0
        for per, meta, prior in cache.values():
            for c, hyb, hs in per:
                po, pc, *_ = dependency_prediction(c, hyb, hs, meta, prior, p)
                ok += (po == c['truth']['origin'] and pc == c['truth']['category']); n += 1
        results.append({**p, 'dev_joint_acc': ok / n, 'n': n})
    best = max(results, key=lambda r: (r['dev_joint_acc'], -r['lambda'], r['gamma_off'], -r['beta_t']))
    sel = {k: best[k] for k in ('lambda', 'gamma_off', 'beta_t')}
    (OUT / 'dev_grid.json').write_text(json.dumps(results, indent=1))
    (OUT / 'selected_params.json').write_text(json.dumps({'selected': sel, 'dev_joint_acc': best['dev_joint_acc'],
                                                          'dev_seeds': D['seeds']['dev']}, indent=1))
    print(json.dumps(sel), best['dev_joint_acc'])


def test(force=False):
    if (OUT / 'results_cases.jsonl').exists() and not force:
        sys.exit('test results already exist; test seeds run once (pass --force to overwrite deliberately)')
    sel = json.loads((OUT / 'selected_params.json').read_text())['selected']
    manifest = {'design_sha256': sha(HERE / 'design.json'), 'generator_sha256': sha(HERE / 'generate.py'),
                'runner_sha256': sha(HERE / 'run.py'), 'selected_params': sel,
                'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    start_typesense()
    try:
        ver = ts('GET', '/debug').get('version')
        all_rows, all_cases = [], []
        for s in D['seeds']['test']:
            cases, rows = run_round(s, sel)
            all_rows += rows; all_cases += cases
            print(s, {a: sum(r['arms'][a]['joint_ok'] for r in rows) for a in ARMS}, flush=True)
    finally:
        stop_typesense()
    with open(OUT / 'cases.jsonl', 'w') as f:
        for c in all_cases:
            f.write(json.dumps(c) + '\n')
    with open(OUT / 'results_cases.jsonl', 'w') as f:
        for r in all_rows:
            f.write(json.dumps(r) + '\n')
    r1 = [r for r in all_rows if r['round'] == D['seeds']['test'][0]]
    tests = holm([mcnemar(all_rows, 'HYB', 'DEP'), mcnemar(all_rows, 'KW', 'HYB'),
                  mcnemar(all_rows, 'KW', 'DEP'), mcnemar(all_rows, 'GRAPH', 'DEP')])
    summary = {
        'pooled': {'n': len(all_rows), 'arms': summarize(all_rows, ARMS)},
        'round1': {'seed': D['seeds']['test'][0], 'n': len(r1), 'arms': summarize(r1, ARMS)},
        'per_round_joint': {s: {a: sum(r['arms'][a]['joint_ok'] for r in all_rows if r['round'] == s) for a in ARMS}
                            for s in D['seeds']['test']},
        'mcnemar_joint': tests,
        'by_category_pooled': breakdown(all_rows, ARMS, 'category'),
        'by_category_round1': breakdown(r1, ARMS, 'category'),
        'by_symptom_hops': breakdown(all_rows, ARMS, 'symptom_hops'),
        'by_origin_visible': breakdown(all_rows, ARMS, 'origin_visible'),
        'by_stale_graph': breakdown(all_rows, ARMS, 'stale_graph'),
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
    import sentence_transformers, sklearn  # noqa
    (OUT / 'environment.json').write_text(json.dumps({
        'typesense_image': IMAGE, 'typesense_version': ver, 'python': platform.python_version(),
        'numpy': np.__version__, 'sentence_transformers': sentence_transformers.__version__,
        'embedding_model': 'sentence-transformers/all-MiniLM-L6-v2', 'platform': platform.platform()}, indent=1))
    print(json.dumps(summary['pooled']['arms'], indent=1)[:4000])


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'dev'
    dev() if mode == 'dev' else test(force='--force' in sys.argv)
