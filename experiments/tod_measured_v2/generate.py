"""Deterministic case + history generator for the telecom order diagnosis experiment (paper v2).

Everything is driven by design.json. Ground truth (origin component, category) is fixed by the
generator; the arms in run.py only ever see event text, component ids, timestamps and the
(possibly stale) dependency graph.
"""
from __future__ import annotations
import json, random
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / 'design.json').read_text())
STAGES = D['stages']
TEAMS = D['teams']
CP = D['case_process']


def concrete(comp: str, seg: str) -> str:
    return D['segment_components'][comp][seg] if comp in D['segment_components'] else comp


def graph(seg: str) -> dict[str, set[str]]:
    """dependent -> direct dependencies, for one segment."""
    g: dict[str, set[str]] = {}
    for i, st in enumerate(STAGES):
        deps = {concrete(c, seg) for c in D['dependencies'].get(st, [])}
        deps.add('message_bus')
        if i > 0:
            deps.add(STAGES[i - 1])
        g[st] = deps
    g['order_orchestrator'] = set(STAGES) | {'message_bus'}
    for deps in list(g.values()):
        for c in deps:
            g.setdefault(c, set())
    return g


def upstream_closure(g: dict[str, set[str]], node: str) -> set[str]:
    seen, stack = {node}, [node]
    while stack:
        for d in g.get(stack.pop(), ()):
            if d not in seen:
                seen.add(d); stack.append(d)
    return seen


def origin_labels() -> list[tuple[str, str]]:
    out = set()
    for cat, spec in D['categories'].items():
        for o in spec['origins']:
            for seg in D['segments']:
                out.add((concrete(o, seg), cat))
    return sorted(out)


def phrase(concept: str, team: str) -> str:
    return D['concepts'][concept][team]


def event(rng, comp, concept, t, code=None):
    team = rng.choice(TEAMS)
    text = f"{D['aliases'][comp][team]}: {phrase(concept, team)}"
    if code:
        text += f" {code}"
    return {'component': comp, 'time': t, 'stream': rng.choice(D['streams']), 'text': text}


def pick(rng, weights: dict[str, float]) -> str:
    keys = list(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]


def _first_stage(rng, spec_origin) -> str:
    fs = spec_origin['first_stage']
    if fs.startswith('ANY_FROM:'):
        start = STAGES.index(fs.split(':', 1)[1])
        return rng.choice(STAGES[start:-1])
    return fs


def make_case(rng, cid: str, cat: str, seg: str) -> dict:
    spec = D['categories'][cat]
    o_generic = rng.choice(sorted(spec['origins']))
    o_spec = spec['origins'][o_generic]
    origin = concrete(o_generic, seg)
    first = _first_stage(rng, o_spec)
    fi = STAGES.index(first)

    hops = pick(rng, CP['symptom_hops'])
    if hops == 'orchestrator':
        symptom = 'order_orchestrator'
        between = STAGES[fi:]
    else:
        si = min(fi + int(hops), len(STAGES) - 1)
        symptom = STAGES[si]
        between = STAGES[fi:si]

    t_origin = rng.randint(0, 60)
    t_symptom = t_origin + rng.randint(120, 900)
    events = []
    origin_visible = rng.random() < CP['p_origin_visible']
    if origin_visible:
        code = spec['code'] if rng.random() < CP['p_origin_code'] else None
        events.append(event(rng, origin, rng.choice(o_spec['concepts']), t_origin, code))
    prop = [s for s in between if s != symptom]
    rng.shuffle(prop)
    prop = sorted(prop[:rng.randint(0, CP['propagation_events_max'])], key=STAGES.index)
    for k, st in enumerate(prop):
        t = t_origin + (t_symptom - t_origin) * (k + 1) // (len(prop) + 1)
        events.append(event(rng, st, rng.choice(spec['symptom_concepts']), t))
    scode = rng.choice(D['generic_symptom_codes']) if rng.random() < CP['p_symptom_generic_code'] else None
    sym = event(rng, symptom, rng.choice(spec['symptom_concepts']), t_symptom, scode)
    sym['text'] = f"{seg} order {cid} " + sym['text']
    events.append(sym)

    g = graph(seg)
    up = upstream_closure(g, symptom)
    other_cats = [c for c in D['categories'] if c != cat]
    for _ in range(rng.randint(CP['noise_events']['min'], CP['noise_events']['max'])):
        kind = pick(rng, CP['noise_types'])
        if kind == 'off_segment':
            oseg = rng.choice([s for s in D['segments'] if s != seg])
            comp = concrete(rng.choice(['SEG_NE', 'SEG_INVENTORY']), oseg)
            oc = rng.choice(other_cats + [cat])
            concept = rng.choice([c for o in D['categories'][oc]['origins'].values() for c in o['concepts']])
            events.append(event(rng, comp, concept, rng.randint(0, t_symptom + 300)))
        elif kind == 'downstream_after_symptom':
            down = [s for s in STAGES if symptom == 'order_orchestrator' or STAGES.index(s) >= STAGES.index(symptom)] or [symptom]
            events.append(event(rng, rng.choice(down + [symptom]), rng.choice(['BENIGN_RETRY', 'GENERIC_FAIL']),
                                t_symptom + rng.randint(5, 600)))
        elif kind == 'upstream_decoy_before_symptom':
            cands = sorted(c for c in up if c not in (origin, symptom, 'order_orchestrator'))
            comp = rng.choice(cands)
            oc = rng.choice(other_cats)
            concept = rng.choice([c for o in D['categories'][oc]['origins'].values() for c in o['concepts']])
            code = D['categories'][oc]['code'] if rng.random() < CP['p_decoy_code'] else None
            events.append(event(rng, comp, concept, rng.randint(0, t_symptom - 1), code))
        else:
            comp = rng.choice(['notification_gateway', 'product_catalog'])
            events.append(event(rng, comp, rng.choice(['BENIGN_RETRY', 'QUEUE_BACKLOG', 'GENERIC_FAIL']),
                                rng.randint(0, t_symptom + 600)))
    events.sort(key=lambda e: (e['time'], e['component']))

    stale = rng.random() < CP['p_stale_graph']
    return {
        'case_id': cid, 'segment': seg, 'symptom_component': symptom, 'symptom_time': t_symptom,
        'events': events,
        'stale_graph': stale, 'stale_edge': [first, origin] if stale else None,
        'truth': {'origin': origin, 'category': cat, 'first_stage': first,
                  'symptom_hops': hops, 'origin_visible': origin_visible},
    }


def make_cases(seed: int) -> list[dict]:
    rng = random.Random(seed)
    cats = [c for c, n in D['cases_per_round'].items() for _ in range(n)]
    rng.shuffle(cats)
    return [make_case(rng, f"R{seed}-{i:03d}", cat, D['segments'][i % 3]) for i, cat in enumerate(cats)]


def make_history(seed: int) -> list[dict]:
    rng = random.Random(seed + D['seeds']['history_offset'])
    hp = D['history_process']
    docs = []
    for cat, spec in D['categories'].items():
        for n in range(D['history_per_category']):
            seg = rng.choice(D['segments'])
            c = make_case(rng, f"H{seed}-{cat[:3]}{n:03d}", cat, seg)
            o_generic = next(k for k in spec['origins'] if concrete(k, seg) == c['truth']['origin'])
            team = rng.choice(TEAMS)
            sym = next(e for e in c['events'] if e['component'] == c['symptom_component'] and e['time'] == c['symptom_time'])
            timeline = [e['text'] for e in c['events'] if e['time'] < c['symptom_time']
                        and e['component'] in upstream_closure(graph(seg), c['symptom_component'])
                        and e['component'] not in (c['truth']['origin'],)]
            noise = [e['text'] for e in c['events'] if e['text'] not in timeline and e is not sym]
            root_concept = rng.choice(spec['origins'][o_generic]['concepts'])
            root = f"Root cause: {D['aliases'][c['truth']['origin']][team]} {phrase(root_concept, team)}"
            if rng.random() < hp['p_root_code']:
                root += f" {spec['code']}"
            parts = [f"Incident ({seg}). Reported: {sym['text'].split(' ', 3)[-1]}."]
            if timeline:
                parts.append('Timeline: ' + '; '.join(timeline[:2]) + '.')
            if noise and rng.random() < hp['p_noise_line']:
                parts.append('Also seen: ' + rng.choice(noise) + '.')
            parts.append(root + '.')
            parts.append(f"Fix: {spec['fix'][rng.choice(TEAMS)]}.")
            docs.append({'id': c['case_id'], 'text': ' '.join(parts), 'origin': c['truth']['origin'],
                         'category': cat, 'segment': seg})
    return docs


if __name__ == '__main__':
    import sys
    s = int(sys.argv[1]) if len(sys.argv) > 1 else 11
    cs, hs = make_cases(s), make_history(s)
    print(len(cs), len(hs))
    print(json.dumps(cs[0], indent=1))
    print(hs[0]['text'])
