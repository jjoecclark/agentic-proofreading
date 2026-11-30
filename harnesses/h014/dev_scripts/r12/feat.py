import sys; sys.path.insert(0,'.')
from common import *
from bs import poly
import networkx as nx, splitwin
gt = json.load(open('/work/harness/data/split_gt_r12.json')); st = json.load(open(f'{C}/bs_state.json'))
for t in sorted(gt):
    d = load(t); G = d['G']; pos = d['pos']
    H = G.subgraph(max(nx.connected_components(G), key=len)).copy(); n = H.number_of_nodes()
    P, arc = poly(t); m = (st[t]['a'] + st[t]['b']) / 2
    i = min(np.searchsorted(arc, m) - 1, len(P) - 2); i = max(i, 0)
    path = st[t]['path']; u, v = path[i], path[i+1]
    bs = splitwin.bridge_sizes(H, next(iter(H.nodes)))
    bal = {frozenset(e): min(s, n - s) for e, s in bs.items()}
    # nearest bridge on the path around i
    best = None
    for k in range(max(0, i-3), min(len(path)-1, i+4)):
        e = frozenset((path[k], path[k+1]))
        if e in bal and (best is None or abs(k - i) < abs(best[0] - i)): best = (k, bal[e])
    srt = sorted(bal.values(), reverse=True)
    rank = None if best is None else srt.index(best[1])
    nb100 = sum(x >= 100 for x in srt); nb50 = sum(x >= 50 for x in srt)
    print(t, gt[t]['verified'], n, 'cut_bridge', best, 'rank', rank, 'nb>=100', nb100, 'nb>=50', nb50, 'deg', G.degree(u), G.degree(v))
