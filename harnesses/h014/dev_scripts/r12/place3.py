import sys; sys.path.insert(0,'.'); sys.path.insert(0,'/work/harness')
from common import *; from probe import *
import splitwin as SW, bridgedet as BD
from place2 import fine_of
from concurrent.futures import ThreadPoolExecutor
SE = json.load(open(f'{C}/scaneval.json'))
def mk(t):
    d = load(t); G = d['G']; pos = d['pos']
    gb = SW.global_balanced(G); u, w_ = gb[0], gb[1]
    pu, _ = SW.side_walk(G, u, w_); pv, _ = SW.side_walk(G, w_, u)
    path = list(reversed(pu)) + list(pv)
    cs = BD.scan_candidates(G, pos, path, u, w_)
    a, b, m, _ = cs[SE[t][2]['scan_k']]
    ia, ib = path.index(a), path.index(b)
    a1 = path[max(ia - 1, 0)] if ia < ib else path[min(ia + 1, len(path) - 1)]
    b1 = path[min(ib + 1, len(path) - 1)] if ia < ib else path[max(ib - 1, 0)]
    F = fine_of(t); w = world(t)
    near = lambda p: float(F['arc'][int(np.argmin(np.linalg.norm(F['fine'] - p, axis=1)))])
    P = lambda s: snap(t, SW.at(F['fine'], F['arc'], s), w)
    S = lambda n: snap(t, pos[n], w)
    sm, sa, sb = near(m), near(pos[a]), near(pos[b])
    return t, {'mid2': (P(sm - 2000), P(sm + 2000)), 'a2': (P(sa - 2000), P(sa + 2000)), 'b2': (P(sb - 2000), P(sb + 2000)),
               'mid3': (P(sm - 3000), P(sm + 3000)), 'D': (S(a), S(b)), 'E': (S(a1), S(b1)), 'Ba': (S(a1), S(b)), 'Cb': (S(a), S(b1))}
with ThreadPoolExecutor(8) as ex: Q = dict(ex.map(mk, sorted(SE)))
ks = list(next(iter(Q.values())))
rids = {k: submit({t: ([q[k][0]], [q[k][1]]) for t, q in Q.items() if q[k][0] and q[k][1]}) for k in ks}
R = {k: result(r) for k, r in rids.items()}
for t in sorted(Q): print(t, 'dGT %.1f' % SE[t][3], ' '.join(f"{k}:{'HIT' if R[k].get(t,(0,'na'))[0] else R[k].get(t,(0,'na'))[1][:6]}" for k in ks))
for k in ks: print(k, sum(R[k][t][0] for t in R[k]))
