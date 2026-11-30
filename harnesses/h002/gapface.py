"""Detect a false split across missing / unsegmented sections ("gap face").

In a box around a near-contact of segments A and B, if no z-section holds both A and B, and A's
last section facing B overlaps B's first section facing A in xy (IoU >= MIN_IOU), the two are
the two cut faces of one neurite broken by a gap in z. Returns the faces' points.
"""
import numpy as np

MIN_IOU = 0.1
HALF = (1000.0, 1000.0, 600.0)


def _nearest_true(mask2d, yx):
    idx = np.argwhere(mask2d)
    d = np.linalg.norm(idx - np.asarray(yx)[None], axis=1)
    return idx[int(np.argmin(d))]


def gap_face(world, a, b, center):
    c = np.asarray(center, float)
    h = np.asarray(HALF)
    vol = world.segmentation([(c - h).tolist(), (c + h).tolist()], (16, 16, 40))
    v = vol.data_zyx
    A = v == np.uint64(int(a))
    B = v == np.uint64(int(b))
    za = np.nonzero(A.any((1, 2)))[0]
    zb = np.nonzero(B.any((1, 2)))[0]
    if len(za) == 0 or len(zb) == 0:
        return None
    if za.max() < zb.min():
        lo, hi, L, H, lo_is_a = za.max(), zb.min(), A, B, True
    elif zb.max() < za.min():
        lo, hi, L, H, lo_is_a = zb.max(), za.min(), B, A, False
    else:
        return None
    m1, m2 = L[lo], H[hi]
    inter = (m1 & m2).sum()
    iou = inter / max(1, (m1 | m2).sum())
    if iou < MIN_IOU:
        return {"iou": float(iou)}
    ov = m1 & m2
    yx = np.argwhere(ov).mean(0)
    p1 = _nearest_true(m1, yx)
    p2 = _nearest_true(m2, yx)
    res = np.asarray(vol.resolution_nm_xyz, float)
    org = np.asarray(vol.origin_nm_xyz, float)
    q1 = org + (np.array([p1[1], p1[0], lo]) + 0.5) * res
    q2 = org + (np.array([p2[1], p2[0], hi]) + 0.5) * res
    pa, pb = (q1, q2) if lo_is_a else (q2, q1)
    return {"iou": float(iou), "area": int(inter), "gap_sections": int(hi - lo - 1),
            "pa": pa.tolist(), "pb": pb.tolist()}


def z_separability(world, a, b, center):
    """How well a z-plane separates A from B near `center` (1.0 = A entirely on one side).
    Returns (sep, n_sections_with_both) or None. Synapsing neurons that touch side by side give
    low sep with A and B sharing every section; a falsely split neurite's two ends are stacked in z."""
    c = np.asarray(center, float)
    h = np.asarray(HALF)
    v = world.segmentation([(c - h).tolist(), (c + h).tolist()], (16, 16, 40)).data_zyx
    ca = (v == np.uint64(int(a))).sum((1, 2)).astype(float)
    cb = (v == np.uint64(int(b))).sum((1, 2)).astype(float)
    if ca.sum() == 0 or cb.sum() == 0:
        return None
    fa = np.cumsum(ca) / ca.sum()
    fb = np.cumsum(cb) / cb.sum()
    sep = max(((fa + 1 - fb) / 2).max(), ((1 - fa + fb) / 2).max())
    return float(sep), int(((ca > 0) & (cb > 0)).sum())
