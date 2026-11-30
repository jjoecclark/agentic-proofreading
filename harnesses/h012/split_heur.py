"""Split heuristics on the L2 graph."""
import numpy as np
import networkx as nx

import geom


def l2_graph(world, root):
    g = world.l2_graph(int(root))
    pos, ap = world.l2_positions(g.l2_ids)
    ids = [int(x) for x in g.l2_ids]
    G = nx.Graph()
    for i, n in enumerate(ids):
        G.add_node(n, pos=np.asarray(pos[i], float), ap=bool(ap[i]))
    for a, b in g.edges:
        a, b = int(a), int(b)
        G.add_edge(a, b, w=float(np.linalg.norm(G.nodes[a]["pos"] - G.nodes[b]["pos"])) + 1.0)
    return G


def bridge_splits(G):
    """For every bridge (u, v): size of the part containing u after removing it.
    Returns list of (u, v, size_u, n). Linear time via the bridge tree."""
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    n = G.number_of_nodes()
    br = list(nx.bridges(G))
    H = G.copy(); H.remove_edges_from(br)
    comp = {}
    sizes = []
    for k, c in enumerate(nx.connected_components(H)):
        for x in c:
            comp[x] = k
        sizes.append(len(c))
    T = nx.Graph()
    T.add_nodes_from(range(len(sizes)))
    for u, v in br:
        T.add_edge(comp[u], comp[v], e=(u, v))
    root = 0
    parent = {root: None}
    order = list(nx.dfs_preorder_nodes(T, root))
    for a, b in nx.dfs_edges(T, root):
        parent[b] = a
    sub = {k: sizes[k] for k in T.nodes}
    for k in reversed(order):
        if parent[k] is not None:
            sub[parent[k]] += sub[k]
    out = []
    for a, b, d in T.edges(data=True):
        u, v = d["e"]
        child = b if parent.get(b) == a else a
        s_child = sub[child]
        s_u = s_child if comp[u] == child else n - s_child
        out.append((u, v, s_u, n))
    return out


def balanced_bridge(G):
    bs = bridge_splits(G)
    if not bs:
        return None
    u, v, su, n = max(bs, key=lambda x: min(x[2], x[3] - x[2]))
    return u, v, su, n


def split_decision(world, root, G, u, v, side_u):
    pu, pv = G.nodes[u]["pos"], G.nodes[v]["pos"]
    s = geom.snap_to_segment(world, root, pu)
    t = geom.snap_to_segment(world, root, pv)
    if s is None or t is None:
        return None
    return {"decision_version": "1", "action": "split",
            "sources_nm_xyz": [[float(x) for x in s]], "sinks_nm_xyz": [[float(x) for x in t]]}
