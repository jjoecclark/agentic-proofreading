from feat import *
def bridge_cands(G, pos, nms=5000, minside=20):
    n = G.number_of_nodes()
    out = []
    for a, b in nx.bridges(G):
        H = G.copy(); H.remove_edge(a, b)
        s = len(nx.node_connected_component(H, a)); m = min(s, n - s)
        if m >= minside: out.append((m, a, b))
    out.sort(reverse=True)
    keep = []
    for m, a, b in out:
        p = (pos[a] + pos[b]) / 2
        if all(np.linalg.norm(p - q) > nms for _, _, _, q in keep): keep.append((m, a, b, p))
    return keep
if __name__ == '__main__':
    import sys
    R = []
    for t in tasks('split'):
        if t not in GT: continue
        d = load(t); G = graph(d); pos = d['pos']
        if len(pos) > 2500: continue
        c = np.array(GT[t]['c'])
        k = bridge_cands(G, pos)
        ds = [np.linalg.norm(p - c) for _, _, _, p in k]
        r3 = next((i for i, x in enumerate(ds) if x < 3000), None)
        r5 = next((i for i, x in enumerate(ds) if x < 5000), None)
        print(t, len(pos), 'ncand', len(k), 'rank<3um', r3, 'rank<5um', r5, 'minside', k[r3][0] if r3 is not None else None, flush=True)
