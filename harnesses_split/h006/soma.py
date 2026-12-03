"""Soma detection from the mesh: voxelize the surface, fill holes slice by slice along all three axes,
EDT; somata are blobs with radius >= ~1.8 um (neurites are thinner)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def thick_volume(V, F, res=300.0, max_vox=60e6):
    lo = V.min(0) - 2 * res
    ext = V.max(0) - lo + 2 * res
    while np.prod(ext / res) > max_vox:
        res *= 1.25
    shape = np.ceil(ext / res).astype(int) + 1
    P = np.concatenate([V, V[F].mean(1), (V[F[:, 0]] + V[F[:, 1]]) / 2])
    ijk = np.floor((P - lo) / res).astype(int)
    vol = np.zeros(shape[::-1], bool)  # z,y,x
    vol[ijk[:, 2], ijk[:, 1], ijk[:, 0]] = True
    vol = ndi.binary_closing(vol, iterations=1)
    filled = vol.copy()
    for ax in range(3):
        f = np.zeros_like(vol)
        for k in range(vol.shape[ax]):
            sl = [slice(None)] * 3
            sl[ax] = k
            s = vol[tuple(sl)]
            if s.any():
                f[tuple(sl)] = ndi.binary_fill_holes(s)
        filled |= f
    edt = ndi.distance_transform_edt(filled) * res
    return filled, edt, lo, res


def find_somas(V, F, min_r=1800.0, sep=6000.0, log=print):
    filled, edt, lo, res = thick_volume(V, F)
    cand = np.argwhere(edt >= min_r)
    out = []
    if len(cand):
        vals = edt[cand[:, 0], cand[:, 1], cand[:, 2]]
        for k in np.argsort(-vals):
            p = lo + (cand[k][::-1] + 0.5) * res
            if all(np.linalg.norm(p - q) > sep for q, _ in out):
                out.append((p, float(vals[k])))
            if len(out) >= 8:
                break
    return out
