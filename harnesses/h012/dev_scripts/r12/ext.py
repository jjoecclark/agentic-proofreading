import sys; sys.path.insert(0,'.')
from common import *
import networkx as nx, geom
from concurrent.futures import ThreadPoolExecutor
K = 8
def fps(t):
    d = load(t)
    if 'G' not in d: return None
    G, pos = d['G'], d['pos']
    comp = max(nx.connected_components(G), key=len)
    H = G.subgraph(comp)
    s = next(iter(comp))
    dd = nx.single_source_dijkstra_path_length(H, s, weight='w')
    e = [max(dd, key=dd.get)]
    mind = dict(nx.single_source_dijkstra_path_length(H, e[0], weight='w'))
    while len(e) < K:
        x = max(mind, key=mind.get); e.append(x)
        d2 = nx.single_source_dijkstra_path_length(H, x, weight='w')
        for k in mind: mind[k] = min(mind[k], d2[k])
    w = world(t)
    pts = []
    for x in e:
        p = snap(t, pos[x], w)
        pts.append(p)
    return t, e, pts
out = {}
with ThreadPoolExecutor(8) as ex:
    for r in ex.map(fps, tasks('split')):
        if r: out[r[0]] = {'ext': [int(x) for x in r[1]], 'pts': r[2]}
json.dump(out, open(f'{C}/ext.json', 'w'))
print(len(out), sum(any(p is None for p in v['pts']) for v in out.values()))
