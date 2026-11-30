"""Gap-face merge rule (re-implementation of h002's rule, see NOTES).

A neurite that the segmentation broke across missing / unsegmented z-sections leaves two cut faces
that face each other across the gap: A's last section and B's first section overlap in xy.
Two different synapsing neurons almost never do that (train: 15/200 no_merge pairs had a
z-gap-separated near-contact, all with IoU = 0).
"""
import numpy as np
from concurrent.futures import ThreadPoolExecutor

import geom

NEAR_NM = 300.0
MIN_IOU = 0.1
MAX_CLUSTERS = 30


def near_clusters(va, vb):
    return geom.contacts(va, vb, touch_nm=NEAR_NM, link=1000.0)[:MAX_CLUSTERS]


def face_at(world, a, b, center, half=(1000.0, 1000.0, 600.0)):
    c = np.asarray(center, float)
    h = np.asarray(half, float)
    vol = world.segmentation([(c - h).tolist(), (c + h).tolist()], (16, 16, 40))
    seg = vol.data_zyx
    A = seg == np.uint64(int(a))
    B = seg == np.uint64(int(b))
    za = np.nonzero(A.any(axis=(1, 2)))[0]
    zb = np.nonzero(B.any(axis=(1, 2)))[0]
    if len(za) == 0 or len(zb) == 0:
        return None
    if len(np.intersect1d(za, zb)):
        return None
    if za.max() < zb.min():
        fa, fb = za.max(), zb.min()
    elif zb.max() < za.min():
        fa, fb = za.min(), zb.max()
    else:
        return None   # interleaved sections
    ma, mb = A[fa], B[fb]
    inter = int((ma & mb).sum())
    union = int((ma | mb).sum())
    iou = inter / union if union else 0.0
    if iou < MIN_IOU:
        return {"iou": iou, "score": 0.0}
    # points: voxel of each face nearest the overlap centroid
    ov = np.argwhere(ma & mb)
    cyx = ov.mean(0)
    res = np.asarray(vol.resolution_nm_xyz, float)
    org = np.asarray(vol.origin_nm_xyz, float)

    def pick(m, z):
        idx = np.argwhere(m)
        k = int(np.argmin(((idx - cyx) ** 2).sum(1)))
        y, x = idx[k]
        return org + (np.array([x, y, z]) + 0.5) * res
    return {"iou": iou, "score": inter * iou, "gap": int(abs(int(fb) - int(fa))) - 1,
            "pa": pick(ma, fa), "pb": pick(mb, fb)}


def find_gap_face(world, a, b, va, vb, log=print):
    cl = near_clusters(va, vb)
    if not cl:
        return None

    def f(c):
        try:
            return face_at(world, a, b, c["center"])
        except Exception as e:  # noqa: BLE001
            log(f"gapface error {e!r}")
            return None
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(f, cl))
    good = [r for r in res if r is not None and r["score"] > 0]
    log(f"gapface: {len(cl)} near clusters, {sum(r is not None for r in res)} z-separated, "
        f"{len(good)} faces {[round(r['iou'], 2) for r in good]}")
    if not good:
        return None
    return max(good, key=lambda r: r["score"])
