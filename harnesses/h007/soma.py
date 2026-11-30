"""Soma-like blob detection and a two-soma split locator.

Blob detection: voxelize mesh vertices at 400 nm, close, fill holes per z-slice, 3D EDT; local maxima
with EDT >= 1.2 um (>= 5 um apart, max 25) are candidates. Each one is verified on the real
segmentation: 16 nm cutouts (9 x 9 um, 3 sections at dz = -400, 0, +400 nm), mask of the root,
holes filled (nucleus may be its own segment), 2D EDT max (on a 64 nm grid) = inscribed radius.
"""
import numpy as np
import networkx as nx
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor

import geom


def blob_candidates(v, vox=400.0, thr=1200.0, max_n=25, sep=5000.0):
    lo = v.min(0)
    idx = ((v - lo) / vox).astype(int)
    sh = idx.max(0) + 3
    occ = np.zeros(sh[::-1], bool)
    occ[idx[:, 2] + 1, idx[:, 1] + 1, idx[:, 0] + 1] = True
    occ = ndi.binary_closing(occ, iterations=1)
    fill = np.stack([ndi.binary_fill_holes(s) for s in occ])
    edt = ndi.distance_transform_edt(fill) * vox
    mx = ndi.maximum_filter(edt, size=9)
    pk = np.argwhere((edt == mx) & (edt >= thr))
    val = edt[tuple(pk.T)]
    o = np.argsort(-val)
    pk, val = pk[o], val[o]
    pts = (pk[:, ::-1] - 1 + 0.5) * vox + lo
    keep = []
    for p, vv in zip(pts, val):
        if all(np.linalg.norm(p - q[0]) > sep for q in keep):
            keep.append((p, float(vv)))
            if len(keep) >= max_n:
                break
    return keep


def verify_radius(world, root, p, half=4500.0):
    best = 0.0
    for dz in (-400, 0, 400):
        c = np.asarray(p, float) + [0, 0, dz]
        vol = world.segmentation([[c[0] - half, c[1] - half, c[2]], [c[0] + half, c[1] + half, c[2] + 40]],
                                 (16, 16, 40))
        m = vol.data_zyx[0][::4, ::4] == np.uint64(int(root))
        if not m.any():
            continue
        m = ndi.binary_fill_holes(m)
        best = max(best, float(ndi.distance_transform_edt(m).max() * 64))
    return best


def find_blobs(world, root, v, thr=1200.0, threads=6):
    cands = blob_candidates(v)

    def f(c):
        try:
            return verify_radius(world, root, c[0])
        except Exception:
            return 0.0
    with ThreadPoolExecutor(threads) as ex:
        rs = list(ex.map(f, cands))
    out = [{"p": c[0], "edt": c[1], "r": r} for c, r in zip(cands, rs)]
    return [b for b in out if b["r"] >= thr], out


def l2_nx(world, root):
    g = world.l2_graph(int(root))
    pos, ap = world.l2_positions(g.l2_ids)
    ids = [int(x) for x in g.l2_ids]
    ix = {n: i for i, n in enumerate(ids)}
    pos = np.asarray(pos, float)
    G = nx.Graph()
    G.add_nodes_from(range(len(ids)))
    for a, b in g.edges:
        i, j = ix[int(a)], ix[int(b)]
        G.add_edge(i, j, w=float(np.linalg.norm(pos[i] - pos[j])) + 1.0)
    return G, pos


def soma_path(G, pos, pa, pb):
    """L2 shortest path between nodes nearest to points pa, pb."""
    t = cKDTree(pos)
    comp = max(nx.connected_components(G), key=len)
    sub = np.array(sorted(comp))
    ts = cKDTree(pos[sub])
    a = int(sub[ts.query(pa)[1]])
    b = int(sub[ts.query(pb)[1]])
    if a == b:
        return None
    return nx.shortest_path(G, a, b, weight="w")


def pick_junction(path, pos, pa, pb, mode="far"):
    P = pos[path]
    if mode == "bridge":
        G = pick_junction.G
        on = set(zip(path[:-1], path[1:])) | set(zip(path[1:], path[:-1]))
        best, bv = None, -1
        H = G.subgraph(max(nx.connected_components(G), key=len))
        n = H.number_of_nodes()
        for u, v in nx.bridges(H):
            if (u, v) in on:
                H2 = H.copy(); H2.remove_edge(u, v)
                s = len(nx.node_connected_component(H2, u))
                if min(s, n - s) > bv:
                    bv, best = min(s, n - s), path.index(u) if path.index(u) < path.index(v) else path.index(v)
        if best is not None:
            pick_junction.info = ["bridge", bv, n]
            return best
        mode = "mid"
    if mode == "mid":
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        return int(np.argmin(np.abs(d - d[-1] / 2)))
    # farthest from the segment pa-pb
    ab = pb - pa
    tt = np.clip(((P - pa) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    dist = np.linalg.norm(P - (pa + tt[:, None] * ab), axis=1)
    return int(np.argmax(dist))


def refine_neck(world, root, G, pos, path, j, span=(-1, 0, 1, 2), log=print):
    """Supervoxel min-cut (neck.analyze) in the L2 chunks around path edge (j, j+1), between the
    faces leading toward soma A (path[0]) and soma B (path[-1]). Returns best result or None."""
    import neck
    res = []
    for d in span:
        k = j + d
        if k <= 0 or k >= len(path) - 1:
            continue
        x = path[k]
        comps = neck.components_without(G, x)
        ca = [c for c in comps if path[0] in c]
        cb = [c for c in comps if path[-1] in c]
        if not ca or not cb or ca[0] is cb[0]:
            continue
        try:
            r = neck.analyze(world, root, G, pos, x, [ca[0], cb[0]], min_side=1)
        except Exception as e:  # noqa: BLE001
            log(f"neck error {e!r}")
            r = None
        if r:
            r["k"] = k
            res.append(r)
    if not res:
        return None, []
    return min(res, key=lambda r: r["ratio"]), res
