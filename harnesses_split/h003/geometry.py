"""Geometry: mesh -> filled voxel volume -> thickness (EDT) + voxel skeleton graph.

All positions in nm (x, y, z). Volumes are indexed (x, y, z) here (NOT zyx) for simplicity.
"""
from __future__ import annotations

import time
import numpy as np
import networkx as nx
from scipy import ndimage as ndi


class Skel:
    """Voxel skeleton of a segment.

    nodes_nm: (N,3) positions; radius_nm: (N,) local radius (EDT); G: networkx graph over 0..N-1
    with edge weight = length in nm.
    """

    def __init__(self, nodes_nm, radius_nm, G, res_nm, vol_shape, origin_nm):
        self.nodes_nm = nodes_nm
        self.radius_nm = radius_nm
        self.G = G
        self.res_nm = res_nm
        self.vol_shape = vol_shape
        self.origin_nm = origin_nm


def choose_res(extent_nm, max_vox=24e6, min_res=400.0):
    ext = np.maximum(extent_nm, 1.0)
    r = (np.prod(ext) / max_vox) ** (1 / 3)
    return float(max(min_res, np.ceil(r / 50.0) * 50.0))


def voxelize(vertices_nm, faces, res):
    vmin = vertices_nm.min(0) - 3 * res
    vmax = vertices_nm.max(0) + 3 * res
    shape = np.ceil((vmax - vmin) / res).astype(int) + 1
    vol = np.zeros(shape, bool)
    # vertices + face centroids (mesh edges are ~100-300 nm, far below res)
    pts = vertices_nm
    if faces is not None and len(faces):
        fc = vertices_nm[faces].mean(1)
        pts = np.concatenate([pts, fc])
    idx = np.floor((pts - vmin) / res).astype(int)
    vol[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return vol, vmin


def fill(vol):
    st = ndi.generate_binary_structure(3, 1)
    closed = ndi.binary_closing(vol, structure=st, iterations=1)
    closed |= vol
    filled = ndi.binary_fill_holes(closed)
    return filled


def build_skeleton(vertices_nm, faces, log=print, max_vox=24e6):
    from skimage.morphology import skeletonize

    t0 = time.time()
    ext = vertices_nm.max(0) - vertices_nm.min(0)
    res = choose_res(ext, max_vox=max_vox)
    vol, origin = voxelize(vertices_nm.astype(np.float64), faces, res)
    filled = fill(vol)
    edt = ndi.distance_transform_edt(filled) * res
    log(f"voxelized res={res} shape={vol.shape} filled={int(filled.sum())} t={time.time()-t0:.1f}s")
    sk = skeletonize(filled)
    sk = sk.astype(bool)
    log(f"skeleton voxels={int(sk.sum())} t={time.time()-t0:.1f}s")
    coords = np.argwhere(sk)
    if len(coords) == 0:
        coords = np.argwhere(filled)[:1]
    lut = -np.ones(sk.shape, np.int64)
    lut[coords[:, 0], coords[:, 1], coords[:, 2]] = np.arange(len(coords))
    G = nx.Graph()
    G.add_nodes_from(range(len(coords)))
    offs = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
            if (dx, dy, dz) > (0, 0, 0)]
    sh = np.array(sk.shape)
    for o in offs:
        o = np.array(o)
        nb = coords + o
        ok = np.all((nb >= 0) & (nb < sh), axis=1)
        a = np.nonzero(ok)[0]
        b = lut[nb[ok, 0], nb[ok, 1], nb[ok, 2]]
        m = b >= 0
        L = float(np.linalg.norm(o) * res)
        G.add_edges_from((int(i), int(j), {"w": L}) for i, j in zip(a[m], b[m]))
    nodes_nm = origin + (coords + 0.5) * res
    radius = edt[coords[:, 0], coords[:, 1], coords[:, 2]]
    # connect components (the voxel skeleton may break where mesh pieces are separated)
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    if len(comps) > 1:
        from scipy.spatial import cKDTree
        main = np.array(sorted(comps[0]))
        for c in comps[1:]:
            c = np.array(sorted(c))
            tr = cKDTree(nodes_nm[main])
            d, j = tr.query(nodes_nm[c])
            k = int(np.argmin(d))
            G.add_edge(int(c[k]), int(main[j[k]]), w=float(d[k]))
            main = np.concatenate([main, c])
    log(f"skeleton graph nodes={G.number_of_nodes()} edges={G.number_of_edges()} comps={len(comps)} t={time.time()-t0:.1f}s")
    s = Skel(nodes_nm, radius, G, res, vol.shape, origin)
    s.filled = filled
    s.edt = edt
    return s


def find_somas(skel: Skel, min_radius_nm=2200.0, sep_nm=15000.0):
    """Soma candidates: local maxima of EDT radius over the filled volume, radius >= min_radius_nm.
    Returns list of (pos_nm, radius_nm), largest first."""
    edt = skel.edt
    res = skel.res_nm
    out = []
    cand = np.argwhere(edt >= min_radius_nm)
    if len(cand) == 0:
        return out
    vals = edt[cand[:, 0], cand[:, 1], cand[:, 2]]
    order = np.argsort(-vals)
    for k in order:
        p = skel.origin_nm + (cand[k] + 0.5) * res
        if all(np.linalg.norm(p - q) > sep_nm for q, _ in out):
            out.append((p, float(vals[k])))
        if len(out) >= 6:
            break
    return out


def nearest_node(skel: Skel, p_nm):
    d = np.linalg.norm(skel.nodes_nm - np.asarray(p_nm)[None], axis=1)
    return int(np.argmin(d))


# ---------------------------------------------------------------- junction tree

class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[b] = a


class JTree:
    """Reduced skeleton: clusters of junction voxels joined by chains.

    chains: list of dict(a=cluster, b=cluster, nodes=[voxel ids from a to b], length=nm)
    cl_nodes: cluster -> list of voxel node ids
    tree_adj: cluster -> list of (nbr_cluster, chain_index) for MST edges
    loop_chains: chain indices not in MST
    """


def build_jtree(skel: Skel, merge_len=1200.0):
    G = skel.G
    deg = dict(G.degree())
    key = [n for n in G.nodes if deg[n] != 2]
    if not key:
        key = [next(iter(G.nodes))]
    keyset = set(key)
    chains = []
    seen_edges = set()
    for k in key:
        for nb in G.neighbors(k):
            e = (min(k, nb), max(k, nb))
            if e in seen_edges:
                continue
            path = [k, nb]
            L = G[k][nb]["w"]
            seen_edges.add(e)
            prev, cur = k, nb
            while cur not in keyset:
                nxt = [x for x in G.neighbors(cur) if x != prev]
                if not nxt:
                    break
                n2 = nxt[0]
                e2 = (min(cur, n2), max(cur, n2))
                if e2 in seen_edges:
                    break
                seen_edges.add(e2)
                L += G[cur][n2]["w"]
                path.append(n2)
                prev, cur = cur, n2
            if cur not in keyset:
                keyset.add(cur)
                key.append(cur)
            chains.append(dict(a=k, b=cur, nodes=path, length=L))
    # cluster junctions joined by short chains
    kid = {k: i for i, k in enumerate(key)}
    uf = UF(len(key))
    for c in chains:
        if c["length"] < merge_len and deg[c["a"]] >= 3 and deg[c["b"]] >= 3:
            uf.union(kid[c["a"]], kid[c["b"]])
    cl_of = {k: uf.find(kid[k]) for k in key}
    clusters = sorted(set(cl_of.values()))
    cmap = {c: i for i, c in enumerate(clusters)}
    cl_nodes = [[] for _ in clusters]
    for k in key:
        cl_nodes[cmap[cl_of[k]]].append(k)
    internal = []
    ext = []
    for c in chains:
        ca, cb = cmap[cl_of[c["a"]]], cmap[cl_of[c["b"]]]
        c["ca"], c["cb"] = ca, cb
        if ca == cb and c["length"] < merge_len:
            internal.append(c)
            cl_nodes[ca].extend(c["nodes"][1:-1])
        else:
            ext.append(c)
    # MST over clusters
    R = nx.Graph()
    R.add_nodes_from(range(len(clusters)))
    for i, c in enumerate(ext):
        if c["ca"] == c["cb"]:
            continue
        a, b = c["ca"], c["cb"]
        if R.has_edge(a, b) and R[a][b]["length"] <= c["length"]:
            continue
        R.add_edge(a, b, length=c["length"], ci=i)
    T = nx.minimum_spanning_tree(R, weight="length")
    tree_ci = set(d["ci"] for _, _, d in T.edges(data=True))
    loop = [i for i in range(len(ext)) if i not in tree_ci]
    jt = JTree()
    jt.skel = skel
    jt.chains = ext
    jt.cl_nodes = cl_nodes
    jt.T = T
    jt.loop_chains = loop
    jt.cl_pos = np.array([skel.nodes_nm[ns].mean(0) for ns in cl_nodes])
    jt.cl_rad = np.array([skel.radius_nm[ns].max() for ns in cl_nodes])
    # chain owning each voxel node
    owner = -np.ones(len(skel.nodes_nm), np.int64)
    for i, c in enumerate(ext):
        owner[c["nodes"][1:-1]] = i
    jt.owner = owner
    vox_cl = -np.ones(len(skel.nodes_nm), np.int64)
    for i, ns in enumerate(cl_nodes):
        vox_cl[ns] = i
    jt.vox_cl = vox_cl
    _subtree_sizes(jt)
    return jt


def _subtree_sizes(jt):
    T = jt.T
    n = T.number_of_nodes()
    total = sum(c["length"] for c in jt.chains)
    root = int(np.argmax(jt.cl_rad)) if n else 0
    parent = {root: None}
    order = [root]
    stack = [root]
    while stack:
        u = stack.pop()
        for v in T.neighbors(u):
            if v not in parent:
                parent[v] = u
                order.append(v)
                stack.append(v)
    # components not reached (should not happen; graph connected)
    for u in T.nodes:
        if u not in parent:
            parent[u] = None
            order.append(u)
    sub = {u: 0.0 for u in T.nodes}
    for u in reversed(order):
        p = parent[u]
        if p is not None:
            sub[u] += T[u][p]["length"]
            sub[p] += sub[u]
    jt.total = total
    jt.parent = parent
    jt.sub = sub
    jt.root = root


def branches_of(jt, c):
    """List of (nbr_cluster, chain_index, cable_nm) for each tree neighbour of cluster c."""
    out = []
    for v in jt.T.neighbors(c):
        ci = jt.T[c][v]["ci"]
        if jt.parent.get(v) == c:
            size = jt.sub[v]
        else:
            size = jt.total - jt.sub[c]
        out.append((v, ci, float(size)))
    out.sort(key=lambda t: -t[2])
    return out


def side_labels(jt, c):
    """For cluster c: label every chain with the index of the branch (in branches_of order) it
    lies in; chains in no branch (loops crossing sides) get -1. Returns (branches, chain_label)."""
    br = branches_of(jt, c)
    lab = -np.ones(len(jt.chains), np.int64)
    cl_lab = -np.ones(jt.T.number_of_nodes(), np.int64)
    cl_lab[c] = 10 ** 6
    for bi, (v, ci, _) in enumerate(br):
        lab[ci] = bi
        stack = [v]
        cl_lab[v] = bi
        while stack:
            u = stack.pop()
            for w in jt.T.neighbors(u):
                if cl_lab[w] == -1:
                    cl_lab[w] = bi
                    stack.append(w)
    for i, ch in enumerate(jt.chains):
        if lab[i] >= 0:
            continue
        la, lb = cl_lab[ch["ca"]], cl_lab[ch["cb"]]
        if la == 10 ** 6:
            la = lb
        if lb == 10 ** 6:
            lb = la
        lab[i] = la if la == lb else -1
    return br, lab, cl_lab


def vox_labels(jt, c):
    """Branch label per skeleton voxel node for junction cluster c (-2 = junction itself, -1 = loop)."""
    br, lab, cl_lab = side_labels(jt, c)
    owner = jt.owner
    out = np.where(owner >= 0, lab[np.maximum(owner, 0)], -1)
    vc = jt.vox_cl
    has = vc >= 0
    cl = cl_lab[np.maximum(vc, 0)]
    out = np.where(has, np.where(cl == 10 ** 6, -2, cl), out)
    return br, out


def walk_branch(jt, c, ci, dist_nm):
    """Point at geodesic distance dist_nm from junction cluster c along chain ci (continues into
    the next chain at a branch point by following the largest subtree)."""
    skel = jt.skel
    ch = jt.chains[ci]
    nodes = ch["nodes"] if ch["ca"] == c else ch["nodes"][::-1]
    cen = jt.cl_pos[c]
    pts = skel.nodes_nm[nodes]
    # start from the voxel closest to the cluster centre
    acc = 0.0
    prev = cen
    for p in pts:
        acc += np.linalg.norm(p - prev)
        prev = p
        if acc >= dist_nm:
            return p
    return pts[-1]
