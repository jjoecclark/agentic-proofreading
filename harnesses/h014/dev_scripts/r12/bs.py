"""Binary search of the true cut along the L2 path r -> x (x = nearest separated extremity).
python bs.py init | round"""
import sys; sys.path.insert(0,'.')
from common import *; from probe import *
import networkx as nx
from concurrent.futures import ThreadPoolExecutor
E = json.load(open(f'{C}/ext.json')); S = json.load(open(f'{C}/ext_sep.json'))
ST = f'{C}/bs_state.json'
def poly(t):
    d = load(t); st = json.load(open(ST))[t]
    P = d['pos'][st['path']]
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    return P, arc
def at(P, arc, s):
    s = min(max(s, 0), arc[-1]); i = min(np.searchsorted(arc, s, 'right') - 1, len(P) - 2)
    u = (s - arc[i]) / max(arc[i+1] - arc[i], 1e-9); return P[i] * (1 - u) + P[i+1] * u
if len(sys.argv) > 1 and sys.argv[1] == 'init':
    st = {}
    for t, e in E.items():
        s = S[t]
        if not any(s): continue
        d = load(t); G = d['G']
        cands = [e['ext'][k+1] for k in range(7) if s[k]]
        paths = [nx.shortest_path(G, e['ext'][0], x, weight='w') for x in cands]
        p = min(paths, key=lambda p: nx.path_weight(G, p, 'w'))
        k = cands.index(p[-1]) + 1
        P = d['pos'][p]; L = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
        st[t] = {'path': [int(x) for x in p], 'a': 0.0, 'b': L, 'pa': e['pts'][0], 'pb': e['pts'][k], 'hist': []}
        print(t, len(p), round(L))
    json.dump(st, open(ST, 'w'))
elif len(sys.argv) > 1 and sys.argv[1] == 'round':
    st = json.load(open(ST)); NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    act = [t for t in st if st[t]['b'] - st[t]['a'] > 1200]
    def mk(t):
        P, arc = poly(t); a, b = st[t]['a'], st[t]['b']
        w = world(t)
        return t, [(a + (b - a) * k / (NQ + 1), snap(t, at(P, arc, a + (b - a) * k / (NQ + 1)), w)) for k in range(1, NQ + 1)]
    with ThreadPoolExecutor(8) as ex: Q = dict(ex.map(mk, act))
    rids = []
    for k in range(NQ):
        dec = {t: ([st[t]['pa']], [Q[t][k][1]]) for t in act if Q[t][k][1] is not None}
        rids.append(submit(dec)); print('submitted', rids[-1], flush=True)
    R = [result(r) for r in rids]
    for t in act:
        res = [sep(R[k][t]) if t in R[k] else None for k in range(NQ)]
        st[t]['hist'].append([[Q[t][k][0], res[k]] for k in range(NQ)])
        # first separated query; interval = (last non-sep before it, it)
        a, b = st[t]['a'], st[t]['b']
        pts = [(a, False)] + [(Q[t][k][0], res[k]) for k in range(NQ)] + [(b, True)]
        j = next(i for i, (s_, r_) in enumerate(pts) if r_ is True)
        i = max(i for i in range(j) if pts[i][1] is False) if any(pts[i][1] is False for i in range(j)) else 0
        st[t]['a'], st[t]['b'] = pts[i][0], pts[j][0]
        print(t, ''.join('?' if r is None else 'S' if r else '.' for r in res), round(st[t]['b'] - st[t]['a']))
    json.dump(st, open(ST, 'w'))
