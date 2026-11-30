"""Split heuristic for very large segments (>= BIG_L2 L2 nodes; on train these are all split tasks).

Spectral (Fiedler) sweep cut of the L2 graph: the place where two big parts of the segment are joined
by the fewest L2 edges, relative to the smaller part's size (conductance-like ratio cut).
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh

import geom


def load_l2(world, root):
    g = world.l2_graph(int(root))
    ids = np.asarray(g.l2_ids, dtype=np.uint64)
    pos, ap = world.l2_positions(ids)
    idx = {int(x): i for i, x in enumerate(ids)}
    e = np.array([[idx[int(a)], idx[int(b)]] for a, b in g.edges], dtype=np.int64).reshape(-1, 2)
    return np.asarray(pos, float), np.asarray(ap, bool), e


def largest_component(n, e):
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    k, lab = connected_components(A, directed=False)
    big = np.argmax(np.bincount(lab))
    keep = np.where(lab == big)[0]
    return keep


def fiedler_cut(pos, e, min_frac=0.05):
    """Returns (i, j, small_side_mask) for the best sweep cut; i on side S, j on the other."""
    n = len(pos)
    keep = largest_component(n, e)
    remap = -np.ones(n, int); remap[keep] = np.arange(len(keep))
    ee = remap[e]; ee = ee[(ee >= 0).all(1)]
    ee = ee[ee[:, 0] != ee[:, 1]]
    m = len(keep)
    W = coo_matrix((np.ones(2 * len(ee)), (np.r_[ee[:, 0], ee[:, 1]], np.r_[ee[:, 1], ee[:, 0]])),
                   shape=(m, m)).tocsr()
    W.data[:] = 1.0
    d = np.asarray(W.sum(1)).ravel()
    Dm = diags(1.0 / np.sqrt(np.maximum(d, 1e-9)))
    L = diags(np.ones(m)) - Dm @ W @ Dm
    vals, vecs = eigsh(L, k=2, sigma=-1e-3, which="LM")
    f = Dm @ vecs[:, np.argsort(vals)[1]]
    order = np.argsort(f)
    rank = np.empty(m, int); rank[order] = np.arange(m)
    # sweep: cut size after putting the first k nodes (by f) in S
    r0, r1 = rank[ee[:, 0]], rank[ee[:, 1]]
    lo, hi = np.minimum(r0, r1), np.maximum(r0, r1)
    # edge crosses cut at k (S = ranks < k) iff lo < k <= hi
    delta = np.zeros(m + 1); np.add.at(delta, lo + 1, 1); np.add.at(delta, hi + 1, -1)
    cut = np.cumsum(delta)[: m + 1]
    vol = np.cumsum(d[order]); vtot = vol[-1]
    ks = np.arange(1, m)
    volS = vol[ks - 1]
    score = cut[ks] / np.minimum(volS, vtot - volS)
    ok = (ks >= min_frac * m) & (ks <= (1 - min_frac) * m)
    score[~ok] = np.inf
    k = ks[int(np.argmin(score))]
    crossing = np.where((lo < k) & (hi >= k))[0]
    S = np.zeros(n, bool); S[keep[order[:k]]] = True
    pairs = [(keep[ee[c, 0]], keep[ee[c, 1]]) for c in crossing]
    pairs = [(a, b) if S[a] else (b, a) for a, b in pairs]
    return pairs, S, float(score[k - 1]) if False else float(np.min(score))


def decide(world, root, log=print):
    pos, ap, e = load_l2(world, root)
    pairs, S, sc = fiedler_cut(pos, e)
    log(f"fiedler cut: {len(pairs)} crossing edges, |S|={S.sum()} of {len(S)}, score {sc:.4f}")
    if not pairs:
        return None
    # use the crossing edge whose endpoints are both non-approximate and closest together
    pairs.sort(key=lambda p: (ap[p[0]] or ap[p[1]], np.linalg.norm(pos[p[0]] - pos[p[1]])))
    i, j = pairs[0]
    s = geom.snap_to_segment(world, root, pos[i])
    t = geom.snap_to_segment(world, root, pos[j])
    if s is None or t is None:
        return None
    return {"decision_version": "1", "action": "split",
            "sources_nm_xyz": [[float(x) for x in s]], "sinks_nm_xyz": [[float(x) for x in t]],
            "notes": f"fiedler cut {len(pairs)} edges, |S|={int(S.sum())}/{len(S)}"}


def bridge_candidates(n, e, min_piece=20, max_frac=0.5):
    """Bridges whose child side (away from the largest 2-edge-connected block) is a piece of
    >= min_piece L2 nodes and that attach directly at a branching block (not mid-cable).
    Returns list of (inner_node, outer_node, piece_node_indices)."""
    import networkx as nx
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(map(tuple, e))
    cc = max(nx.connected_components(G), key=len)
    G = G.subgraph(cc).copy()
    br = list(nx.bridges(G))
    H = G.copy(); H.remove_edges_from(br)
    comp = {}
    members = []
    for k, c in enumerate(nx.connected_components(H)):
        for x in c:
            comp[x] = k
        members.append(list(c))
    T = nx.Graph(); T.add_nodes_from(range(len(members)))
    for u, v in br:
        T.add_edge(comp[u], comp[v], e=(u, v))
    root = max(range(len(members)), key=lambda k: len(members[k]))
    parent = {root: None}
    order = list(nx.dfs_preorder_nodes(T, root))
    for a, b in nx.dfs_edges(T, root):
        parent[b] = a
    sub = {k: len(members[k]) for k in T.nodes}
    for k in reversed(order):
        if parent[k] is not None:
            sub[parent[k]] += sub[k]
    N = len(cc)
    out = []
    for c in T.nodes:
        p = parent.get(c)
        if p is None:
            continue
        s = sub[c]
        if s < min_piece or s > max_frac * N:
            continue
        # attach at a branching place: parent block has >=3 tree neighbours, or is a big block
        if T.degree(p) < 3 and len(members[p]) < 3:
            continue
        u, v = T.edges[p, c]["e"]
        inner, outer = (u, v) if comp[u] == p else (v, u)
        # collect the piece
        stack, piece = [c], []
        while stack:
            k = stack.pop(); piece.extend(members[k])
            stack.extend(ch for ch in T.neighbors(k) if parent.get(ch) == k)
        out.append((inner, outer, piece))
    return out
