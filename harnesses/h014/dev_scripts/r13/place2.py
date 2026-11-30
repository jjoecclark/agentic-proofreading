import sys, json, pickle
sys.path.insert(0, '/work/harness')
from concurrent.futures import ThreadPoolExecutor
from feat import *; from cands2 import top_cands; from iface2 import interface
import geom, probe
from collections import Counter
OFFS = (700, 1200, 2000, 3000)
def placements(t, a, b, extra=None):
    d = load(t, mesh=True); pos = d['pos']; w = world(t); r = d['root']
    out = {'L2ab': (geom.snap_to_segment(w, r, pos[a]), geom.snap_to_segment(w, r, pos[b]))}
    I = interface(d['v'], pos[a], pos[b])
    if I is not None:
        p, n, k = I
        for off in OFFS:
            out[f'IF{off}'] = (geom.snap_to_segment(w, r, p - off * n, half=(400, 400, 120)), geom.snap_to_segment(w, r, p + off * n, half=(400, 400, 120)))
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
    return t, placements(t, a, b)
mode = sys.argv[1]
if mode == 'top1':
    ts = [t for t in tasks('split') if len(load(t)['ids']) <= 3000]
else:
    ts = ['t_24234195', 't_5d1aec27', 't_6497c338', 't_6e7e8d43', 't_97340ebf', 't_a68669f5', 't_b00a0eb6', 't_d488c805']
res = {}
with ThreadPoolExecutor(8) as ex:
    for t, o in ex.map(job, [(t, mode) for t in ts]):
        if o: res[t] = o
keys = sorted(set(k for o in res.values() for k in o))
rids = {}
for k in keys:
    dec = {t: ([o[k][0]], [o[k][1]]) for t, o in res.items() if k in o and o[k][0] is not None and o[k][1] is not None}
    rids[k] = probe.submit(dec)
for k, rid in rids.items():
    r = probe.result(rid)
    print(mode, k, 'hits', sum(v[0] for v in r.values()), '/', len(r), sorted(t for t, v in r.items() if v[0]), dict(Counter(v[1] for v in r.values())), flush=True)
