"""Membrane-weighted supervoxel min-cut along a path (split locator, round 9).

A false merge is an agglomeration edge between supervoxels of two different cells; at that interface
the EM shows membrane (dark), while interfaces between supervoxels of one cell (watershed
over-segmentation, chunk faces) run through cytoplasm (bright). We tile the path with cutouts, build
the root's supervoxel adjacency graph with per-edge counts of boundary voxels and their EM
brightness, and take the minimum s-t cut between the two path ends with capacity = sum over boundary
voxel pairs of a brightness weight (dark pairs are cheap to cut).
"""
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order

BOX_HALF = np.array([2000.0, 2000.0, 1000.0])
STEP = 2500.0


def _at(P, arc, s):
    s = float(np.clip(s, 0, arc[-1]))
    k = int(np.clip(np.searchsorted(arc, s) - 1, 0, len(arc) - 2))
    t = (s - arc[k]) / max(arc[k + 1] - arc[k], 1e-9)
    return P[k] + t * (P[k + 1] - P[k])


def fetch_box(world, p, half=BOX_HALF):
    box = [(p - half).tolist(), (p + half).tolist()]
    sv = world.supervoxels(box, (16, 16, 40))
    S = sv.data_zyx
    try:
        E8 = world.em(box, (8, 8, 40)).data_zyx.astype(np.float32)
        z, y, x = S.shape
        E8 = E8[:z, :2 * y, :2 * x]
        if E8.shape != (z, 2 * y, 2 * x):
            pad = [(0, z - E8.shape[0]), (0, 2 * y - E8.shape[1]), (0, 2 * x - E8.shape[2])]
            E8 = np.pad(E8, pad)
        E = E8.reshape(z, y, 2, x, 2).mean(axis=(2, 4))
    except Exception:
        E = None
    return S, E, np.asarray(sv.origin_nm_xyz, float)


def collect(world, root, fine, step=STEP, half=BOX_HALF, workers=6, log=print):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
    centers = [_at(fine, arc, s) for s in np.arange(0, arc[-1] + 1, step)]
    with ThreadPoolExecutor(workers) as ex:
        boxes = list(ex.map(lambda p: _safe(fetch_box, world, p, half), centers))
    boxes = [b for b in boxes if b is not None and b[1] is not None]
    ids = np.unique(np.concatenate([np.unique(b[0]) for b in boxes]))
    ids = ids[ids != 0]
    r = np.asarray(world.roots(ids))
    mine = ids[r == np.uint64(int(root))]
    return boxes, mine, arc


def _safe(f, *a):
    try:
        return f(*a)
    except Exception:
        return None


def build_graph(boxes, mine):
    """Edges between root supervoxels: dict (a, b) -> list of (intensity, x, y, z) arrays; and the
    cytoplasm brightness reference."""
    pairs, ints, xyz = [], [], []
    cyto = []
    vox = {}
    for S, E, org in boxes:
        M = np.isin(S, mine)
        if not M.any():
            continue
        cyto.append(np.median(E[M]))
        zz, yy, xx = np.nonzero(M)
        sel = np.random.default_rng(0).choice(len(zz), min(len(zz), 4000), replace=False)
        for i in sel:
            pass
        # sv centroids (accumulate)
        sv = S[M]
        P = np.stack([org[0] + (xx + 0.5) * 16, org[1] + (yy + 0.5) * 16, org[2] + (zz + 0.5) * 40], 1)
        for k, (a, b) in enumerate(((0, None), (1, None), (2, None))):
            pass
        u, inv = np.unique(sv, return_inverse=True)
        cnt = np.bincount(inv)
        sx = np.stack([np.bincount(inv, P[:, j]) for j in range(3)], 1)
        for s_, c_, p_ in zip(u, cnt, sx):
            if s_ in vox:
                vox[s_][0] += c_
                vox[s_][1] += p_
            else:
                vox[s_] = [c_, p_.copy()]
        for ax in range(3):
            sl0 = [slice(None)] * 3
            sl1 = [slice(None)] * 3
            sl0[ax] = slice(0, -1)
            sl1[ax] = slice(1, None)
            A, B = S[tuple(sl0)], S[tuple(sl1)]
            m = M[tuple(sl0)] & M[tuple(sl1)] & (A != B)
            if not m.any():
                continue
            ea, eb = A[m], B[m]
            ia = (E[tuple(sl0)][m] + E[tuple(sl1)][m]) / 2
            z, y, x = np.nonzero(m)
            off = np.zeros(3)
            off[ax] = 0.5
            p = np.stack([org[0] + (x + 0.5 + (off[2])) * 16, org[1] + (y + 0.5 + off[1]) * 16,
                          org[2] + (z + 0.5 + off[0]) * 40], 1)
            lo, hi = np.minimum(ea, eb), np.maximum(ea, eb)
            pairs.append(np.stack([lo, hi], 1))
            ints.append(ia)
            xyz.append(p)
    if not pairs:
        return None
    return (np.concatenate(pairs), np.concatenate(ints), np.concatenate(xyz),
            float(np.median(cyto)), vox)


def weight(I, cyto, dark_frac=0.55, power=2.0, floor=0.01):
    """Per-boundary-voxel capacity: ~1 for cytoplasm-bright, ~floor for membrane-dark."""
    d = dark_frac * cyto
    t = np.clip((I - d) / max(cyto - d, 1.0), 0.0, 1.0)
    return np.maximum(t ** power, floor)


def mincut(pairs, ints, xyz, cyto, vox, pa, pb, r_end=1500.0, **wkw):
    svs = np.array(sorted(vox.keys()), dtype=np.uint64)
    idx = {int(s): i for i, s in enumerate(svs)}
    cen = np.array([vox[s][1] / vox[s][0] for s in svs])
    n = len(svs)
    ia = np.array([idx[int(a)] for a in pairs[:, 0]])
    ib = np.array([idx[int(b)] for b in pairs[:, 1]])
    w = weight(ints, cyto, **wkw)
    # aggregate per edge
    key = ia.astype(np.int64) * n + ib
    uk, inv = np.unique(key, return_inverse=True)
    cap = np.bincount(inv, w)
    ea, eb = (uk // n).astype(np.int64), (uk % n).astype(np.int64)
    src = np.nonzero(np.linalg.norm(cen - pa, axis=1) < r_end)[0]
    snk = np.nonzero(np.linalg.norm(cen - pb, axis=1) < r_end)[0]
    if len(src) == 0:
        src = np.array([int(np.argmin(np.linalg.norm(cen - pa, axis=1)))])
    if len(snk) == 0:
        snk = np.array([int(np.argmin(np.linalg.norm(cen - pb, axis=1)))])
    SC = 1000
    ci = np.maximum(1, np.round(cap * SC)).astype(np.int32)
    BIG = np.int32(2 ** 30)
    S_, T_ = n, n + 1
    rows = np.concatenate([ea, eb, np.full(len(src), S_), snk])
    cols = np.concatenate([eb, ea, src, np.full(len(snk), T_)])
    cc = np.concatenate([ci, ci, np.full(len(src), BIG, np.int32), np.full(len(snk), BIG, np.int32)])
    C = coo_matrix((cc, (rows, cols)), shape=(n + 2, n + 2)).tocsr()
    C.sum_duplicates()
    res = maximum_flow(C, S_, T_)
    if res.flow_value <= 0 or res.flow_value >= BIG:
        return None
    R = (C - res.flow).tocsr()
    R.data[R.data < 0] = 0
    R.eliminate_zeros()
    reach = breadth_first_order(R, S_, directed=True, return_predecessors=False)
    side = np.zeros(n + 2, bool)
    side[reach] = True
    cutm = side[ea] != side[eb]
    # boundary voxels on cut edges
    cut_edges = set((uk[cutm]).tolist())
    vm = np.isin(key, list(cut_edges))
    center = xyz[vm].mean(0) if vm.any() else None
    nvox = int(vm.sum())
    return dict(flow=res.flow_value / SC, center=center, nvox=nvox, mean_I=float(ints[vm].mean()) if vm.any() else None,
                side=side[:n], cen=cen, svs=svs, n_cut_edges=int(cutm.sum()))
