import sys; sys.path.insert(0,'.'); sys.path.insert(0,'/work/harness')
from common import *
import networkx as nx, splitwin as SW, bridgedet as BD, anthropic
from concurrent.futures import ThreadPoolExecutor
cl = anthropic.Anthropic()
gt = json.load(open('/work/harness/data/split_gt_r12.json'))
def cands(t, step=3000):
    d = load(t); G = d['G']; pos = d['pos']
    gb = SW.global_balanced(G); u, w_ = gb[0], gb[1]
    pu, _ = SW.side_walk(G, u, w_); pv, _ = SW.side_walk(G, w_, u)
    path = list(reversed(pu)) + list(pv)
    br = set(frozenset(e) for e in nx.bridges(G))
    out = []; last = None
    for a, b in zip(path[:-1], path[1:]):
        if frozenset((a, b)) not in br: continue
        m = (pos[a] + pos[b]) / 2
        if last is None or np.linalg.norm(m - last) >= step or (a, b) in ((u, w_), (w_, u)):
            out.append((a, b, m)); last = m
    return out
def run(t):
    d = load(t); G = d['G']; pos = d['pos']; c = np.array(gt[t]['c'])
    cs = cands(t)
    def sc(x):
        a, b, m = x
        s, _ = BD.score(cl, d['v'], d['f'], G, pos, a, b, print, n_samples=1)
        return s, np.linalg.norm(m - c) / 1000
    with ThreadPoolExecutor(6) as ex: R = list(ex.map(sc, cs))
    return t, R
ts = sys.argv[1].split(',')
with ThreadPoolExecutor(3) as ex:
    for t, R in ex.map(run, ts):
        best = max(R, key=lambda r: r[0] or -1)
        print(t, 'best', best, 'all', [(r[0], round(r[1], 1)) for r in R], flush=True)
