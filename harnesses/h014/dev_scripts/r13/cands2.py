import networkx as nx, numpy as np
def bridge_sides(G):
    """[(minside, a, b, side_of_a_size)] for every bridge, fast via the bridge tree."""
    n = G.number_of_nodes()
    br = list(nx.bridges(G))
    H = G.copy(); H.remove_edges_from(br)
    comp = {}
    sizes = []
    for k, c in enumerate(nx.connected_components(H)):
        for x in c: comp[x] = k
        sizes.append(len(c))
    T = nx.Graph(); T.add_nodes_from(range(len(sizes)))
    for a, b in br: T.add_edge(comp[a], comp[b], e=(a, b))
    sub = {}
    for cc in nx.connected_components(T):
        r = next(iter(cc))
        order = list(nx.dfs_preorder_nodes(T, r)); par = {r: None}
        for u in order:
            for v in T[u]:
                if v not in par: par[v] = u
        for u in reversed(order):
            sub[u] = sizes[u] + sum(sub[v] for v in T[u] if par.get(v) == u)
        out = []
    res = []
    for a, b in br:
        ca, cb = comp[a], comp[b]
        # child is whichever has the other as parent
        if par.get(cb) == ca: s_b = sub[cb]; s_a = n - s_b
        else: s_a = sub[ca]; s_b = n - s_a
        res.append((min(s_a, s_b), a, b, s_a))
    return res
def top_cands(G, pos, K=5, nms=5000, minside=20):
    out = sorted([r for r in bridge_sides(G) if r[0] >= minside], reverse=True)
    keep = []
    for m, a, b, sa in out:
        p = (pos[a] + pos[b]) / 2
        if all(np.linalg.norm(p - q[3]) > nms for q in keep): keep.append((m, a, b, p))
        if len(keep) >= K: break
    return keep
