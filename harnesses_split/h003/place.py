"""Snap points onto voxels of the segment (so every returned point lies on the root at T)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def snap(world, root, p_nm, half_xy=1200.0, half_z=400.0, res=(16, 16, 40), log=print):
    """Return the segment voxel centre closest to p_nm (preferring voxels away from the boundary),
    or None if the segment is absent from the box."""
    p = np.asarray(p_nm, float)
    for hx, hz, r in ((half_xy, half_z, res), (3000.0, 1200.0, (32, 32, 40)),
                      (6000.0, 2400.0, (64, 64, 40))):
        box = [(p - [hx, hx, hz]).tolist(), (p + [hx, hx, hz]).tolist()]
        try:
            seg = world.segmentation(box, r)
        except Exception as e:  # noqa: BLE001
            log(f"snap: segmentation failed {e}")
            continue
        m = seg.data_zyx == np.uint64(root)
        if not m.any():
            continue
        # in-plane distance to boundary, to avoid edge voxels
        inner = np.zeros(m.shape, float)
        for k in range(m.shape[0]):
            if m[k].any():
                inner[k] = ndi.distance_transform_edt(m[k])
        zz, yy, xx = np.nonzero(m)
        res_a = np.asarray(seg.resolution_nm_xyz, float)
        cen = seg.origin_nm_xyz + (np.stack([xx, yy, zz], 1) + 0.5) * res_a
        d = np.linalg.norm(cen - p[None], axis=1)
        # penalise boundary voxels (depth < 2 voxels)
        depth = inner[zz, yy, xx]
        score = d + np.where(depth >= 2, 0.0, 150.0)
        k = int(np.argmin(score))
        return cen[k], float(d[k])
    return None


def verify(world, root, pts):
    """True for each point whose supervoxel at the 16 nm layer belongs to root."""
    out = []
    for p in pts:
        p = np.asarray(p, float)
        box = [(p - [1, 1, 1]).tolist(), (p + [1, 1, 1]).tolist()]
        try:
            seg = world.segmentation(box, (16, 16, 40))
            idx = seg.index_of(p)
            v = seg.data_zyx[idx]
            out.append(int(v) == int(root))
        except Exception:  # noqa: BLE001
            out.append(False)
    return out
