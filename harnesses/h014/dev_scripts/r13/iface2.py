"""Interface point of an L2 edge (a,b): mesh vertices on the shared chunk face."""
import numpy as np
ORIG = np.array([81600.0, 23040.0, 640.0]); CS = np.array([4096.0, 4096.0, 20480.0])
def chunk(p): return np.floor((np.asarray(p) - ORIG) / CS).astype(int)
def interface(v, pa, pb, tol=40.0, rad=3000.0):
    ca, cb = chunk(pa), chunk(pb); dd = cb - ca
    if np.abs(dd).sum() != 1: return None
    ax = int(np.argmax(np.abs(dd))); s = dd[ax]
    plane = ORIG[ax] + CS[ax] * (max(ca[ax], cb[ax]))
    m = (pa + pb) / 2
    sel = np.abs(v[:, ax] - plane) < tol
    # within both chunks' face rectangle
    lo = ORIG + CS * ca; hi = lo + CS
    for k in range(3):
        if k != ax: sel &= (v[:, k] >= lo[k] - 50) & (v[:, k] <= hi[k] + 50)
    P = v[sel]
    if len(P) == 0: return None
    # cluster face vertices (link 300 nm), pick cluster nearest the a-b segment midpoint
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pr = cKDTree(P).query_pairs(300, output_type='ndarray')
    import scipy.sparse as sp
    A = sp.coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(P), len(P))) if len(pr) else sp.coo_matrix((len(P), len(P)))
    k, lab = connected_components(A, directed=False)
    cents = np.array([P[lab == i].mean(0) for i in range(k)])
    # distance of centroid to the line a-b
    u = (pb - pa); u = u / (np.linalg.norm(u) + 1e-9)
    def dl(c):
        w = c - pa; return np.linalg.norm(w - np.dot(w, u) * u)
    j = int(np.argmin([dl(c) for c in cents]))
    n = np.zeros(3); n[ax] = 1.0 if s > 0 else -1.0   # direction a -> b
    return cents[j], n, k
