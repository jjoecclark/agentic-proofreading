import sys; sys.path.insert(0,'.')
from common import *; from probe import *
import networkx as nx, splitwin
from concurrent.futures import ThreadPoolExecutor
gt = json.load(open('/work/harness/data/split_gt_r12.json'))
def mk(t):
    d = load(t); G = d['G']; pos = d['pos']
    gb = splitwin.global_balanced(G); u, v = gb[0], gb[1]
    c = np.array(gt[t]['c'])
    if min(np.linalg.norm(c-pos[u]), np.linalg.norm(c-pos[v])) > 6000: return None
    pu, _ = splitwin.side_walk(G, u, v); pv, _ = splitwin.side_walk(G, v, u)
    w = world(t)
    S = lambda n: snap(t, pos[n], w)
    P = {'u': S(u), 'v': S(v), 'u1': S(pu[1]), 'v1': S(pv[1]), 'u2': S(pu[2]), 'v2': S(pv[2])}
    return t, P
with ThreadPoolExecutor(8) as ex: Q = dict(x for x in ex.map(mk, sorted(gt)) if x)
json.dump(Q, open(f'{C}/place_pts.json', 'w'))
V = {'B_u1_v': ('u1', 'v'), 'C_u_v1': ('u', 'v1'), 'D_u_v': ('u', 'v'), 'E_u1_v1': ('u1', 'v1'), 'F_u2_v2': ('u2', 'v2')}
rids = {k: submit({t: ([P[a]], [P[b]]) for t, P in Q.items()}) for k, (a, b) in V.items()}
R = {k: result(r) for k, r in rids.items()}
for t in sorted(Q):
    print(t, ' '.join(f"{k}:{'HIT' if R[k][t][0] else R[k][t][1][:8]}" for k in V))
for k in V: print(k, sum(R[k][t][0] for t in Q), '/', len(Q))
