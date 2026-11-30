import sys
from common import *
import soma, networkx as nx
for t in sys.argv[1:]:
    d = cache(t, None); G, pos = d['G'], d['pos']
    blobs = sorted(d['blobs'], key=lambda b:-b['r'])
    A = blobs[0]; B = [b for b in blobs[1:] if np.linalg.norm(b['p']-A['p']) >= 8000][0]
    path = soma.soma_path(G, pos, A['p'], B['p'])
    P = pos[path]; arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    H = G.subgraph(max(nx.connected_components(G), key=len)).copy(); n = H.number_of_nodes()
    on = {}
    for i in range(len(path)-1): on[(path[i], path[i+1])] = i; on[(path[i+1], path[i])] = i
    out = []
    for u, v in nx.bridges(H):
        if (u, v) in on:
            H.remove_edge(u, v); s = len(nx.node_connected_component(H, u)); H.add_edge(u, v)
            i = on[(u, v)]
            out.append((i, round(arc[i]/1000), min(s, n-s)))
    out.sort()
    big = [o for o in out if o[2] >= 30]
    print(t, 'n', n, 'pathlen um', round(arc[-1]/1000), 'pathnodes', len(path), 'bridges', len(out), 'min>=30:', len(big), big[:30])
