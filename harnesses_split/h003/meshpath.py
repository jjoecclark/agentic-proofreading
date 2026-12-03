"""Mesh-connectivity graph of a segment: deduplicated mesh vertices joined by face edges, with the
few disconnected mesh pieces (chunk-boundary seams) linked to the main piece by their nearest vertex
pair. Gives true-connectivity shortest paths and, for every vertex, the position along a path where
its part of the segment attaches (multi-source geodesic distance)."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree


class MeshGraph:
    def __init__(self, V, F, min_link_comp=30):
        q = np.round(np.asarray(V, np.float64) / 8.0).astype(np.int64)
        _, idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel()
        self.inv = inv
        self.P = np.asarray(V, np.float64)[idx]
        n = len(self.P)
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        e = inv[e]
        e = e[e[:, 0] != e[:, 1]]
        w = np.linalg.norm(self.P[e[:, 0]] - self.P[e[:, 1]], axis=1) + 1e-3
        nc, lab = connected_components(coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
        self.ncomp = nc
        sz = np.bincount(lab, minlength=nc)
        main_c = int(np.argmax(sz))
        self.usable = np.ones(n, bool)
        ex, ew = [], []
        if nc > 1:
            order = np.argsort(-sz)
            big = [int(c) for c in order if c != main_c and sz[c] >= min_link_comp]
            small = sz < min_link_comp
            small[main_c] = False
            self.usable = ~small[lab]
            # link each big piece to the nearest vertex of any other big piece (incl. main);
            # then make sure everything reaches main through a second pass on the component graph
            linked = np.zeros(n, bool)
            linked[lab == main_c] = True
            tr_main = cKDTree(self.P[linked])
            main_idx = np.nonzero(linked)[0]
            for c in big:
                vi = np.nonzero(lab == c)[0]
                d, j = tr_main.query(self.P[vi])
                k = int(np.argmin(d))
                ex.append((int(vi[k]), int(main_idx[j[k]])))
                ew.append(max(float(d[k]), 1.0))
        if ex:
            e = np.concatenate([e, np.array(ex)])
            w = np.concatenate([w, np.array(ew)])
        A = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
        self.A = A.maximum(A.T)
        ui = np.nonzero(self.usable)[0]
        self._ui = ui
        self.tree = cKDTree(self.P[ui])
        self.link_gaps = ew

    def nearest(self, p):
        return int(self._ui[self.tree.query(np.asarray(p, float))[1]])

    def path(self, a, b):
        d, pred = dijkstra(self.A, indices=a, return_predecessors=True)
        if not np.isfinite(d[b]):
            return None
        out = [b]
        while out[-1] != a:
            out.append(int(pred[out[-1]]))
        return np.array(out[::-1])

    def attach(self, path_idx):
        """For every vertex: index (into path_idx) of the path vertex it hangs off, and the geodesic
        distance to it. Unreachable vertices take the value of their nearest usable vertex."""
        d, pred, src = dijkstra(self.A, indices=np.asarray(path_idx), min_only=True,
                                return_predecessors=True)
        pos_of = {int(v): i for i, v in enumerate(path_idx)}
        k = np.array([pos_of.get(int(s), -1) for s in src])
        bad = (k < 0) | ~np.isfinite(d)
        if bad.any() and (~bad).any():
            good = np.nonzero(~bad)[0]
            tr = cKDTree(self.P[good])
            _, j = tr.query(self.P[bad])
            k[bad] = k[good[j]]
            d[bad] = d[good[j]]
        return k, d


def smooth_path(P, win=5):
    """Moving-average smoothing of a polyline (keeps the end points)."""
    if len(P) < 2 * win + 1:
        return P.copy()
    c = np.cumsum(np.vstack([np.zeros((1, 3)), P]), axis=0)
    out = P.copy()
    out[win:-win] = (c[2 * win + 1:] - c[:-2 * win - 1]) / (2 * win + 1)
    return out
