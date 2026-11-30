"""Round 13: interface point of an L2 edge (a, b) on the shared L2-chunk face.

Two L2 nodes joined by an edge lie in face-adjacent L2 chunks. The segment's mesh fragments have
(duplicate) vertices on the chunk faces, so the place where the two fragments touch is the cluster of
mesh vertices on that face plane nearest the a-b line. Used to place a split pair +-off nm across the
face when the L2-node pair is far apart (its midpoint is then a poor estimate of the cut location).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def grid(world):
    i = world.info()
    return (np.asarray(i["bounds_nm_xyz"][0], float), np.asarray(i["l2_chunk_size_nm_xyz"], float))


def interface(v, pa, pb, orig, cs, tol=40.0):
    """(point on the face, unit normal a->b) or None."""
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    ca = np.floor((pa - orig) / cs).astype(int)
    cb = np.floor((pb - orig) / cs).astype(int)
    dd = cb - ca
    if np.abs(dd).sum() != 1:
        return None
    ax = int(np.argmax(np.abs(dd)))
    plane = orig[ax] + cs[ax] * max(ca[ax], cb[ax])
    sel = np.abs(v[:, ax] - plane) < tol
    lo = orig + cs * ca
    hi = lo + cs
    for k in range(3):
        if k != ax:
            sel &= (v[:, k] >= lo[k] - 50) & (v[:, k] <= hi[k] + 50)
    P = v[sel]
    if len(P) == 0:
        return None
    pr = cKDTree(P).query_pairs(300, output_type="ndarray")
    n = len(P)
    A = sp.coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)) if len(pr) else sp.coo_matrix((n, n))
    k, lab = connected_components(A, directed=False)
    cents = np.array([P[lab == i].mean(0) for i in range(k)])
    u = pb - pa
    u = u / (np.linalg.norm(u) + 1e-9)
    w = cents - pa
    dl = np.linalg.norm(w - (w @ u)[:, None] * u, axis=1)
    nrm = np.zeros(3)
    nrm[ax] = 1.0 if dd[ax] > 0 else -1.0
    return cents[int(np.argmin(dl))], nrm
