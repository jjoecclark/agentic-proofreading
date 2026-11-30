import networkx as nx
from scipy.spatial import cKDTree
from common import *
def graph(d):
    idx = {int(x): i for i, x in enumerate(d['ids'])}
    G = nx.Graph(); G.add_nodes_from(range(len(idx)))
    for a, b in d['edges']: G.add_edge(idx[int(a)], idx[int(b)])
    return G
def arms(G, pos, i, r, kd, K):
    ball = set(kd.query_ball_point(pos[i], r))
    H = G.subgraph([n for n in G if n not in ball])
    # only components adjacent to ball
    adj = set(m for n in ball for m in G[n] if m not in ball)
    cs = [c for c in nx.connected_components(H) if c & adj]
    return sorted((len(c) for c in cs), reverse=True)
if __name__ == '__main__':
    for t in tasks('split'):
        if t not in GT: continue
        d = load(t); G = graph(d); pos = d['pos']; kd = cKDTree(pos)
        c = np.array(GT[t]['c']); dist, gi = kd.query(c)
        a = arms(G, pos, gi, 3000, kd, 5)
        print(t, len(pos), GT[t]['verified'], 'dist%.0f deg%d' % (dist, G.degree(gi)), a[:6], 'cc', nx.number_connected_components(G))
