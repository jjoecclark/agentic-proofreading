import sys; sys.path.insert(0,'.')
from common import *; from probe import *
import networkx as nx, splitwin as SW
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
gt = json.load(open('/work/harness/data/split_gt_r12.json'))
def fine_of(t):
    d = load(t); G = d['G']; pos = d['pos']; v, f = d['v'], d['f']
    gb = SW.global_balanced(G); u, w_ = gb[0], gb[1]
    pu, _ = SW.side_walk(G, u, w_); pv, _ = SW.side_walk(G, w_, u)
    a, b = pos[pu[-1]], pos[pv[-1]]; c = (pos[u] + pos[w_]) / 2
    tv = cKDTree(v); ma, mb = v[tv.query(a)[1]], v[tv.query(b)[1]]
    lo = np.minimum(np.minimum(ma, mb), c - SW.WIN_HALF) - 3000
    hi = np.maximum(np.maximum(ma, mb), c + SW.WIN_HALF) + 3000
    fine = SW.local_mesh_path(v, f, ma, mb, lo, hi)
    if fine is None: fine = pos[list(reversed(pu)) + list(pv)]
    _, arc = SW.resample(fine, SW.LABEL_STEP)
    near = lambda p: arc[int(np.argmin(np.linalg.norm(fine - p, axis=1)))]
    return dict(fine=fine, arc=arc, sb=near(c), su=near(pos[u]), sv=near(pos[w_]), tv=tv, v=v)
if __name__ == '__main__':
    ts = [t for t in sys.argv[1].split(',')] if len(sys.argv) > 1 else None
    def mk(t):
        d = load(t); pos = d['pos']; G = d['G']
        gb = SW.global_balanced(G); u, w_ = gb[0], gb[1]
        c = np.array(gt[t]['c'])
        if min(np.linalg.norm(c-pos[u]), np.linalg.norm(c-pos[w_])) > 6000: return None
        F = fine_of(t); w = world(t)
        P = lambda s: snap(t, SW.at(F['fine'], F['arc'], s), w)
        V = {'b2': (F['sb'], 2000), 'u2': (F['su'], 2000), 'v2': (F['sv'], 2000), 'b3': (F['sb'], 3000), 'b15': (F['sb'], 1500)}
        return t, {k: (P(s - h), P(s + h)) for k, (s, h) in V.items()}
    with ThreadPoolExecutor(8) as ex: Q = dict(x for x in ex.map(mk, sorted(gt)) if x)
    ks = list(next(iter(Q.values())))
    rids = {k: submit({t: ([q[k][0]], [q[k][1]]) for t, q in Q.items() if q[k][0] and q[k][1]}) for k in ks}
    R = {k: result(r) for k, r in rids.items()}
    for t in sorted(Q): print(t, ' '.join(f"{k}:{'HIT' if R[k].get(t,(0,'na'))[0] else R[k].get(t,(0,'na'))[1][:8]}" for k in ks))
    for k in ks: print(k, sum(R[k][t][0] for t in R[k]), '/', len(Q))
