"""Fine-scale mesh-graph tools for the two-soma split locator."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree


def build(world, root, bridge_nm=150.0):
    m = world.mesh(int(root))
    V = np.asarray(m.vertices_nm_xyz, np.float64)
    F = np.asarray(m.faces)
    u, inv = np.unique(V, axis=0, return_inverse=True)
    inv = inv.ravel()
    F2 = inv[F]
    e = np.concatenate([F2[:, [0, 1]], F2[:, [1, 2]], F2[:, [2, 0]]])
    e = e[e[:, 0] != e[:, 1]]
    n = len(u)
    M = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    k, lab = connected_components(M, directed=False)
    if k > 1:
        tr = cKDTree(u)
        pr = tr.query_pairs(bridge_nm, output_type="ndarray")
        if len(pr):
            pr = pr[lab[pr[:, 0]] != lab[pr[:, 1]]]
            e = np.concatenate([e, pr])
    w = np.linalg.norm(u[e[:, 0]] - u[e[:, 1]], axis=1) + 1.0
    W = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    W = W.maximum(W.T)
    return u, W


def path_between(u, W, pa, pb):
    tr = cKDTree(u)
    a = int(tr.query(pa)[1]); b = int(tr.query(pb)[1])
    d, pred = dijkstra(W, directed=False, indices=a, return_predecessors=True)
    if not np.isfinite(d[b]):
        return None
    p = [b]
    while p[-1] != a:
        p.append(int(pred[p[-1]]))
        if p[-1] < 0:
            return None
    return np.array(p[::-1])


def profile(u, W, path, step=400.0, ball=700.0, lo_arc=None, hi_arc=None, tree=None):
    """Sample the path every `step` nm; at each sample remove a ball and record whether the two path
    ends get disconnected and the vertex counts of their components."""
    P = u[path]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    tr = tree or cKDTree(u)
    a, b = path[0], path[-1]
    out = []
    s = step
    W = W.tocsr()
    n = W.shape[0]
    while s < arc[-1] - step:
        if (lo_arc is None or s >= lo_arc) and (hi_arc is None or s <= hi_arc):
            k = int(np.searchsorted(arc, s))
            c = P[k]
            rm = tr.query_ball_point(c, ball)
            keep = np.ones(n, bool); keep[rm] = False
            if keep[a] and keep[b]:
                idx = np.nonzero(keep)[0]
                sub = W[idx][:, idx]
                kk, lab = connected_components(sub, directed=False)
                pos = np.full(n, -1); pos[idx] = np.arange(len(idx))
                la, lb = lab[pos[a]], lab[pos[b]]
                cnt = np.bincount(lab)
                out.append((float(s), k, bool(la != lb), int(cnt[la]), int(cnt[lb]), len(rm)))
        s += step
    return out, arc
