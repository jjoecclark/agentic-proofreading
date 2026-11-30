import sys, json, pickle
sys.path.insert(0, '/work/harness')
from concurrent.futures import ThreadPoolExecutor
from feat import *; from cands2 import top_cands; from iface2 import interface
from arms_study import arm_list
import geom, probe
from collections import Counter
def placements(t, a, b):
    d = load(t, mesh=True); G = graph(d); pos = d['pos']; w = world(t); r = d['root']; kd = cKDTree(pos)
    H = G.copy(); H.remove_edge(a, b); sideA = nx.node_connected_component(H, a)
    I = interface(d['v'], pos[a], pos[b]); p = I[0] if I is not None else (pos[a] + pos[b]) / 2
    out = {}
    for R in (1000, 1500, 2500):
        arms = arm_list(G, pos, kd, p, r=R, minsz=5)
        S = [x for x in arms if x['end'] in sideA][:2]; K = [x for x in arms if x['end'] not in sideA][:2]
        if not S or not K: continue
        S, K = S[:1], K[:1]
        out[f'ARM{R}'] = ([geom.snap_to_segment(w, r, pos[x['end']]) for x in S], [geom.snap_to_segment(w, r, pos[x['end']]) for x in K])
    return out
def job(args):
    t, mode = args
    d = load(t); G = graph(d); pos = d['pos']
    if mode == 'top1':
        m, a, b, mid = top_cands(G, pos, K=1)[0]
    else:
        dec = json.load(open(f'/work/feedback/rejected/h012/train/{t}/decision.json'))
        ab = json.loads(dec['notes']).get('scan_ab')
        if not ab: return t, None
        path = nx.shortest_path(G, ab[0], ab[1]); a, b = path[-2], path[-1]
    try: return t, placements(t, a, b)
    except Exception as e: print(t, e); return t, None
mode = sys.argv[1]
ts = [t for t in tasks('split') if len(load(t)['ids']) <= 3000] if mode == 'top1' else ['t_24234195', 't_5d1aec27', 't_6497c338', 't_6e7e8d43', 't_97340ebf', 't_a68669f5', 't_b00a0eb6', 't_d488c805']
res = {}
with ThreadPoolExecutor(8) as ex:
    for t, o in ex.map(job, [(t, mode) for t in ts]):
        if o: res[t] = o
keys = sorted(set(k for o in res.values() for k in o))
rids = {}
for k in keys:
    dec = {t: o[k] for t, o in res.items() if k in o and all(x is not None for x in list(o[k][0]) + list(o[k][1]))}
    rids[k] = probe.submit(dec)
for k, rid in rids.items():
    r = probe.result(rid)
    print(mode, k, 'hits', sum(v[0] for v in r.values()), '/', len(r), sorted(t for t, v in r.items() if v[0]), dict(Counter(v[1] for v in r.values())), flush=True)
