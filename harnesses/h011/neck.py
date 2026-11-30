"""Split locator: supervoxel-level "neck" cuts at L2 articulation nodes.

Idea: a false merge joins two cells through a small contact. In the L2 graph the L2 chunk that
holds the contact is an articulation node whose removal leaves two big parts. Inside that chunk,
the root's supervoxels form one piece; the min cut (by interface area) between the faces that lead
to part 1 and the faces that lead to part 2 is the neurite cross-section for a real neuron, but a
small contact for a false merge. neck ratio = min-cut area / min(face area of part 1, of part 2).
"""
import time
import numpy as np
import networkx as nx
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow

OFF = np.array([81600.0, 23040.0, 640.0])
CS = np.array([4096.0, 4096.0, 20480.0])
RES = (32, 32, 40)


def chunk_of(p):
    return tuple(np.floor((np.asarray(p, float) - OFF) / CS).astype(int))


def build_graph(world, root):
    g = world.l2_graph(int(root))
    ids = np.asarray(g.l2_ids, dtype=np.uint64)
    pos, ap = world.l2_positions(ids)
    idx = {int(x): i for i, x in enumerate(ids)}
    G = nx.Graph()
    G.add_nodes_from(range(len(ids)))
    for a, b in np.asarray(g.edges, dtype=np.uint64):
        G.add_edge(idx[int(a)], idx[int(b)])
    return G, np.asarray(pos, float), np.asarray(ap, bool)


def candidates(G, min_side=60):
    """Articulation nodes whose removal leaves >= 2 components of >= min_side nodes.
    Returns list of (node, [component node sets sorted by size desc])."""
    G = G.subgraph(max(nx.connected_components(G), key=len))
    out = []
    for v in nx.articulation_points(G):
        H = G.copy()
        H.remove_node(v)
        comps = sorted(nx.connected_components(H), key=len, reverse=True)
        if len(comps) >= 2 and len(comps[1]) >= min_side:
            out.append((v, comps))
    return out


def candidates_fast(G, min_side=60):
    """Same as candidates() but via the block-cut tree (linear time)."""
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    n = G.number_of_nodes()
    arts = set(nx.articulation_points(G))
    if not arts:
        return []
    blocks = [set(b) for b in nx.biconnected_components(G)]
    T = nx.Graph()
    for i, b in enumerate(blocks):
        T.add_node(("b", i), w=len([x for x in b if x not in arts]))
        for x in b:
            if x in arts:
                T.add_node(("a", x), w=1)
                T.add_edge(("b", i), ("a", x))
    r = next(iter(T.nodes))
    parent = {r: None}
    order = list(nx.dfs_preorder_nodes(T, r))
    for a, b in nx.dfs_edges(T, r):
        parent[b] = a
    sub = {k: T.nodes[k]["w"] for k in T.nodes}
    for k in reversed(order):
        if parent[k] is not None:
            sub[parent[k]] += sub[k]
    out = []
    for x in arts:
        k = ("a", x)
        sizes = [sub[c] for c in T.neighbors(k) if parent.get(c) == k]
        if parent[k] is not None:
            sizes.append(n - sub[k])
        sizes.sort(reverse=True)
        if len(sizes) >= 2 and sizes[1] >= min_side:
            out.append((x, sizes))
    return out


def components_without(G, v):
    H = G.copy()
    H.remove_node(v)
    return sorted(nx.connected_components(H), key=len, reverse=True)


def analyze(world, root, G, pos, v, comps, min_side=60, log=print):
    """Neck analysis at L2 node v. Returns dict or None."""
    ck = np.array(chunk_of(pos[v]))
    lo = OFF + ck * CS
    hi = lo + CS
    vol = world.supervoxels([lo.tolist(), hi.tolist()], RES)
    sv = vol.data_zyx
    org = np.asarray(vol.origin_nm_xyz, float)
    res = np.asarray(vol.resolution_nm_xyz, float)
    u, inv = np.unique(sv, return_inverse=True)
    inv = inv.reshape(sv.shape)
    r = np.asarray(world.roots(u), dtype=np.uint64)
    inroot = (r == np.uint64(int(root))) & (u != 0)
    mask = inroot[inv]
    if mask.sum() == 0:
        return None
    lab, nlab = ndimage.label(mask)
    # L2 nodes in this chunk
    same = [x for x in G.nodes if tuple(chunk_of(pos[x])) == tuple(ck)]
    # component centroids
    cidx = ndimage.center_of_mass(mask, lab, range(1, nlab + 1))
    csz = ndimage.sum(mask, lab, range(1, nlab + 1))
    cent = [org + (np.array(c)[::-1] + 0.5) * res for c in cidx]
    # assign: the component closest to pos[v], among big-enough comps
    order = np.argsort([np.linalg.norm(c - pos[v]) for c in cent])
    if len(same) == 1:
        pick = int(np.argmax(csz)) + 1
    else:
        pick = int(order[0]) + 1
    piece = lab == pick
    # neighbors of v -> which big component, which face
    comp_of = {}
    for ci, c in enumerate(comps):
        for x in c:
            comp_of[x] = ci
    big = [ci for ci, c in enumerate(comps) if len(c) >= min_side]
    nz, ny, nx_ = piece.shape
    face_masks = {}
    # face planes: axis in (x,y,z) and side 0/1
    for ax in range(3):
        for sd in (0, 1):
            arr_ax = 2 - ax  # zyx index
            sl = [slice(None)] * 3
            sl[arr_ax] = 0 if sd == 0 else piece.shape[arr_ax] - 1
            face_masks[(ax, sd)] = tuple(sl)
    term = {ci: np.zeros(piece.shape, bool) for ci in big}
    for nb in G.neighbors(v):
        ci = comp_of.get(nb)
        if ci not in term:
            continue
        nk = np.array(chunk_of(pos[nb]))
        dlt = nk - ck
        nzax = np.nonzero(dlt)[0]
        if len(nzax) != 1 or abs(dlt[nzax[0]]) != 1:
            continue
        ax = int(nzax[0])
        sd = 0 if dlt[ax] < 0 else 1
        sl = face_masks[(ax, sd)]
        fm = np.zeros(piece.shape, bool)
        fm[sl] = piece[sl]
        term[ci] |= fm
    # if a face voxel is claimed by two components: resolve by face patches + nearest neighbor centroid
    claimed = sum(t.astype(int) for t in term.values())
    if (claimed > 1).any():
        amb = claimed > 1
        for t in term.values():
            t[amb] = False
    terms = [(ci, t) for ci, t in term.items() if t.any()]
    if len(terms) < 2:
        return None
    # supervoxel graph inside piece
    pinv = np.where(piece, inv, -1)
    edges = {}
    for arr_ax in range(3):
        a = np.moveaxis(pinv, arr_ax, 0)
        x0, x1 = a[:-1], a[1:]
        m = (x0 >= 0) & (x1 >= 0) & (x0 != x1)
        p, q = x0[m], x1[m]
        lo_, hi_ = np.minimum(p, q), np.maximum(p, q)
        w = 40 * 32 if arr_ax != 0 else 32 * 32  # face area nm^2: z-faces are 32x32, x/y-faces 32x40
        key = lo_.astype(np.int64) * len(u) + hi_
        ks, cnt = np.unique(key, return_counts=True)
        for kk, cc in zip(ks.tolist(), cnt.tolist()):
            edges[kk] = edges.get(kk, 0) + cc * w
    svs = np.unique(pinv[pinv >= 0])
    loc = {int(s): i for i, s in enumerate(svs)}
    ns = len(svs)
    results = []
    tsv = {}
    for ci, t in terms:
        tsv[ci] = np.unique(inv[t])
        tarea = t.sum() * 32 * 40.0  # rough face area
        tsv[(ci, "area")] = tarea
    for i in range(len(terms)):
        for j in range(i + 1, len(terms)):
            ca, cb = terms[i][0], terms[j][0]
            S, T = ns, ns + 1
            rows, cols, caps = [], [], []
            for kk, wgt in edges.items():
                a_, b_ = loc[kk // len(u)], loc[kk % len(u)]
                c = max(1, int(round(wgt / 1000.0)))
                rows += [a_, b_]
                cols += [b_, a_]
                caps += [c, c]
            BIG = 10 ** 9
            sa = set(int(x) for x in tsv[ca]) - set(int(x) for x in tsv[cb])
            sb = set(int(x) for x in tsv[cb]) - set(int(x) for x in tsv[ca])
            if not sa or not sb:
                continue
            for s in sa:
                rows.append(S); cols.append(loc[s]); caps.append(BIG)
            for s in sb:
                rows.append(loc[s]); cols.append(T); caps.append(BIG)
            M = coo_matrix((np.array(caps, np.int32), (rows, cols)), shape=(ns + 2, ns + 2)).tocsr()
            M.sum_duplicates()
            f = maximum_flow(M, S, T)
            cut = f.flow_value  # in units of 1000 nm^2
            # residual reachability from S
            F = f.flow.tocsr() if hasattr(f, "flow") else f.residual.tocsr()
            R = M - F
            R.data[R.data < 0] = 0
            R.eliminate_zeros()
            from scipy.sparse.csgraph import breadth_first_order
            reach = breadth_first_order(R, S, directed=True, return_predecessors=False)
            side = np.zeros(ns + 2, bool)
            side[reach] = True
            areas = [tsv[(ca, "area")] / 1000.0, tsv[(cb, "area")] / 1000.0]
            results.append({"ca": ca, "cb": cb, "cut": float(cut), "fa": areas[0], "fb": areas[1],
                            "side": side[:ns], "svs": svs})
    if not results:
        return None
    best = min(results, key=lambda r: r["cut"] / max(1.0, min(r["fa"], r["fb"])))
    best["ratio"] = best["cut"] / max(1.0, min(best["fa"], best["fb"]))
    # cut location: voxels of piece adjacent across side boundary
    sidevox = np.full(piece.shape, -1, np.int8)
    svpos = {int(s): k for k, s in enumerate(best["svs"])}
    sidemap = np.zeros(len(u), np.int8)
    for s, k in svpos.items():
        sidemap[s] = 1 if best["side"][k] else 2
    sidevox = np.where(piece, sidemap[inv], 0)
    bnd = []
    for arr_ax in range(3):
        a = np.moveaxis(sidevox, arr_ax, 0)
        m = ((a[:-1] == 1) & (a[1:] == 2)) | ((a[:-1] == 2) & (a[1:] == 1))
        idx = np.argwhere(m)
        if len(idx):
            inv_perm = np.argsort([arr_ax] + [i for i in range(3) if i != arr_ax])
            bnd.append(idx[:, inv_perm])
    if not bnd:
        return None
    bnd = np.concatenate(bnd)
    cpt = org + (bnd.mean(0)[::-1] + 0.5) * res
    pts = {}
    for sd in (1, 2):
        sm = sidevox == sd
        inner = ndimage.binary_erosion(sm)
        vox = np.argwhere(inner if inner.any() else sm)
        vp = org + (vox[:, ::-1] + 0.5) * res
        dd = np.linalg.norm(vp - cpt, axis=1)
        target = np.abs(dd - 500.0)
        k = int(np.argmin(target))
        pts[sd] = vp[k]
    best.update({"node": int(v), "cut_nm": cpt, "src": pts[1], "snk": pts[2]})
    del best["side"], best["svs"]
    return best
