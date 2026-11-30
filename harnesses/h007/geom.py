"""Geometry helpers: meshes, contacts, snapping points onto a segment."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def mesh_vertices(world, root):
    m = world.mesh(int(root))
    v = np.asarray(m.vertices_nm_xyz, dtype=np.float64)
    return np.unique(v, axis=0)


def cluster_points(pts, link=1000.0):
    """Single-linkage clusters. Returns list of (n, center, extent) sorted by size."""
    if len(pts) == 0:
        return []
    t = cKDTree(pts)
    pr = t.query_pairs(link, output_type="ndarray")
    n = len(pts)
    m = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n))
    k, lab = connected_components(m, directed=False)
    out = []
    for c in range(k):
        p = pts[lab == c]
        out.append({"n": int(len(p)), "center": p.mean(0), "extent": p.max(0) - p.min(0),
                    "pts": p})
    return sorted(out, key=lambda x: -x["n"])


def contacts(va, vb, touch_nm=60.0, link=1000.0):
    """Contact points of A's vertices within touch_nm of B, clustered."""
    if len(va) > len(vb):
        q, tree = va, cKDTree(vb)
    else:
        q, tree = vb, cKDTree(va)
    d, _ = tree.query(q, distance_upper_bound=touch_nm)
    return cluster_points(q[d < touch_nm], link)


def closest_pair(va, vb):
    """Closest vertices between two vertex sets: (dist, pa, pb)."""
    if len(va) <= len(vb):
        d, i = cKDTree(vb).query(va)
        j = int(np.argmin(d))
        return float(d[j]), va[j], vb[i[j]]
    d, i = cKDTree(va).query(vb)
    j = int(np.argmin(d))
    return float(d[j]), va[i[j]], vb[j]


def snap_to_segment(world, root, p, half=(800, 800, 240)):
    """Nearest voxel center (16x16x40) of `root` to point p, or None."""
    p = np.asarray(p, float)
    for scale in (1, 3):
        h = np.asarray(half, float) * scale
        vol = world.segmentation([(p - h).tolist(), (p + h).tolist()], (16, 16, 40))
        idx = np.argwhere(vol.data_zyx == np.uint64(int(root)))
        if len(idx):
            centers = vol.origin_nm_xyz + (idx[:, ::-1] + 0.5) * vol.resolution_nm_xyz
            d = np.linalg.norm(centers - p, axis=1)
            return centers[int(np.argmin(d))]
    return None
