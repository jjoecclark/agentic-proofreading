"""EM section-defect scanner: where does the segment's skeleton cross blank / badly aligned sections?

False merges in FlyWire concentrate at missing sections and misalignments. For each skeleton node we
look at the EM sections near its z in a small xy window and flag blank or decorrelated sections.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def _section_flags(em):
    """em: (Z, Y, X) float. Returns per-section badness in [0, 1+] (blank=2, decorrelated ~1)."""
    Z = em.shape[0]
    bad = np.zeros(Z)
    std = em.reshape(Z, -1).std(1)
    mean = em.reshape(Z, -1).mean(1)
    blank = (std < 3.0) | (mean < 5.0)
    bad[blank] = 2.0
    cc = np.full(Z - 1, np.nan)
    for k in range(Z - 1):
        if blank[k] or blank[k + 1]:
            continue
        a = em[k].ravel() - em[k].mean()
        b = em[k + 1].ravel() - em[k + 1].mean()
        d = np.sqrt((a * a).sum() * (b * b).sum())
        cc[k] = (a * b).sum() / d if d > 0 else np.nan
    ok = np.isfinite(cc)
    if ok.sum() >= 5:
        med = np.median(cc[ok])
        mad = np.median(np.abs(cc[ok] - med)) + 1e-3
        z = (med - cc) / (1.4826 * mad)
        for k in range(Z - 1):
            if ok[k] and z[k] > 4.0 and cc[k] < med - 0.12:
                bad[k] = max(bad[k], 1.0)
                bad[k + 1] = max(bad[k + 1], 1.0)
    return bad


def scan(world, pts_nm, cell_nm=(4000, 4000, 2400), res=(32, 32, 40), max_boxes=400,
         deadline=None, log=print, threads=8):
    """For each point, badness of sections within +-200 nm in z (max). Points grouped into boxes."""
    pts = np.asarray(pts_nm, float)
    cell = np.asarray(cell_nm, float)
    keys = np.floor(pts / cell).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    out = np.zeros(len(pts))
    if len(uniq) > max_boxes:
        log(f"defect scan: {len(uniq)} boxes > {max_boxes}; scanning a subset")
    order = np.argsort(-np.bincount(inv))[:max_boxes]
    t0 = time.time()

    def work(bi):
        if deadline is not None and time.time() > deadline:
            return bi, None
        lo = uniq[bi] * cell - np.array([0, 0, 200.0])
        hi = (uniq[bi] + 1) * cell + np.array([0, 0, 200.0])
        try:
            em = world.em([lo.tolist(), hi.tolist()], res)
        except Exception as e:  # noqa: BLE001
            return bi, None
        return bi, em

    with ThreadPoolExecutor(threads) as ex:
        for bi, em in ex.map(work, order):
            if em is None:
                continue
            data = em.data_zyx.astype(float)
            sel = np.nonzero(inv == bi)[0]
            r = np.asarray(em.resolution_nm_xyz, float)
            o = np.asarray(em.origin_nm_xyz, float)
            for i in sel:
                p = pts[i]
                ix = int((p[0] - o[0]) / r[0])
                iy = int((p[1] - o[1]) / r[1])
                iz = int((p[2] - o[2]) / r[2])
                hw = int(1000 / r[0])
                sub = data[max(0, iz - 8):iz + 9, max(0, iy - hw):iy + hw, max(0, ix - hw):ix + hw]
                if sub.shape[0] < 3 or sub.shape[1] < 4 or sub.shape[2] < 4:
                    continue
                b = _section_flags(sub)
                c = min(iz, 8)
                out[i] = b[max(0, c - 5):c + 6].max()
    log(f"defect scan {len(order)} boxes, {int((out>=1).sum())}/{len(pts)} pts flagged, {time.time()-t0:.1f}s")
    return out


def path_defects(world, P, step_nm=8000.0, win_nm=1500.0, log=print, threads=8, deadline=None):
    """Find where polyline P (K,3 nm) crosses bad EM sections (blank or decorrelated).
    Returns (flags per path point: 0 ok / 1 decorrelated / 2 blank, list of bad section z values)."""
    P = np.asarray(P, float)
    K = len(P)
    seglen = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    starts = np.arange(0.0, cum[-1] + 1e-6, step_nm)
    stretches = []
    for s in starts:
        idx = np.nonzero((cum >= s - 200) & (cum <= s + step_nm + 200))[0]
        if len(idx) == 0:
            continue
        stretches.append(idx)

    def work(idx):
        if deadline is not None and time.time() > deadline:
            return idx, None, None
        pts = P[idx]
        c = pts.mean(0)
        zlo, zhi = pts[:, 2].min() - 400, pts[:, 2].max() + 400
        # several small columns at the stretch's points (xy follow the path)
        res = {}
        sub = pts[np.linspace(0, len(pts) - 1, min(len(pts), 3)).astype(int)]
        for q in sub:
            lo = [q[0] - win_nm / 2, q[1] - win_nm / 2, zlo]
            hi = [q[0] + win_nm / 2, q[1] + win_nm / 2, zhi]
            try:
                em = world.em([lo, hi], (16, 16, 40))
            except Exception:  # noqa: BLE001
                continue
            d = em.data_zyx.astype(float)
            b = _section_flags(d)
            z0 = em.origin_nm_xyz[2]
            for k in range(len(b)):
                zc = z0 + (k + 0.5) * 40.0
                res[zc] = max(res.get(zc, 0.0), b[k])
        return idx, res, None

    flags = np.zeros(K)
    badz = {}
    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex:
        for idx, res, _ in ex.map(work, stretches):
            if not res:
                continue
            zs = np.array(sorted(res))
            bs = np.array([res[z] for z in zs])
            bad = zs[bs >= 1]
            for z in bad:
                badz[float(z)] = max(badz.get(float(z), 0), float(res[z]))
            for i in idx:
                za = P[i, 2]
                zb = P[min(i + 1, K - 1), 2]
                lo, hi = min(za, zb) - 60, max(za, zb) + 60
                m = (bad >= lo) & (bad <= hi)
                if m.any():
                    flags[i] = max(flags[i], max(res[z] for z in bad[m]))
    log(f"path defects: {len(stretches)} stretches, {int((flags>0).sum())} flagged pts, "
        f"{len(badz)} bad sections, {time.time()-t0:.1f}s")
    return flags, badz
