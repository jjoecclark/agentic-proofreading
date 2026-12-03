"""Shaded, z-buffered mesh rendering (neuroglancer-like 3D look) for Claude.

Triangles are rasterised by sampling points on them (count proportional to their pixel area), with a
z-buffer, Lambert shading from the face normal, and dark silhouette lines where depth jumps, so
neurites that pass in front of each other are visibly separate. Colour per vertex (depth, attachment
position, ...) is modulated by the shading. Overlays (path, labels, markers, grid in um) are drawn with
matplotlib on top of the image."""
from __future__ import annotations

import io
import threading

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import cm  # noqa: E402

VIEWS = [(0, 1, "top view (x right, y down)"), (0, 2, "front view (x right, z down)"),
         (2, 1, "side view (z right, y down)")]
MAX_SAMPLES = 6_000_000


def _nice_step(span):
    for s in (0.5, 1, 2, 5, 10, 20, 25, 50, 100):
        if span / s <= 14:
            return s
    return 200


def raster(V, F, view, lo, hi, W, vcol, view_dir_sign=1.0):
    """V (n,3) nm, F (m,3) faces, vcol (n,3) rgb in [0,1]. lo/hi: 2D window (um) on the view axes.
    Returns rgb image (H,W,3) and depth (H,W) (nan = empty). Viewer looks along +k (smaller k in
    front for 'top' z: z small = nearer the viewer)."""
    i, j, _ = VIEWS[view]
    k = 3 - i - j
    Vu = V / 1000.0
    scale = W / (hi[0] - lo[0])
    H = int(round((hi[1] - lo[1]) * scale))
    H = max(H, 8)
    x = (Vu[:, i] - lo[0]) * scale
    y = (Vu[:, j] - lo[1]) * scale
    z = Vu[:, k] * view_dir_sign
    # faces in window
    fx, fy = x[F], y[F]
    inwin = (fx.max(1) >= 0) & (fx.min(1) < W) & (fy.max(1) >= 0) & (fy.min(1) < H)
    Fw = F[inwin]
    if len(Fw) == 0:
        return np.ones((H, W, 3)), np.full((H, W), np.nan)
    p0, p1, p2 = Vu[Fw[:, 0]], Vu[Fw[:, 1]], Vu[Fw[:, 2]]
    nrm = np.cross(p1 - p0, p2 - p0)
    nn = np.linalg.norm(nrm, axis=1)
    nrm = nrm / np.maximum(nn, 1e-12)[:, None]
    # shading: light from viewer + a bit from upper left
    L = np.zeros(3)
    L[k] = -1.0
    L[i] = -0.35
    L[j] = -0.35
    L /= np.linalg.norm(L)
    sh = 0.35 + 0.65 * np.abs(nrm @ L)
    # pixel area of each face
    a2 = np.abs((fx[inwin, 1] - fx[inwin, 0]) * (fy[inwin, 2] - fy[inwin, 0])
                - (fx[inwin, 2] - fx[inwin, 0]) * (fy[inwin, 1] - fy[inwin, 0])) / 2
    nper = np.clip(np.ceil(a2 * 4.0), 1, 600).astype(np.int64)
    tot = int(nper.sum())
    if tot > MAX_SAMPLES:
        nper = np.maximum(1, (nper * (MAX_SAMPLES / tot)).astype(np.int64))
    rep = np.repeat(np.arange(len(Fw)), nper)
    rng = np.random.default_rng(0)
    r1 = rng.random(len(rep))
    r2 = rng.random(len(rep))
    s = np.sqrt(r1)
    b0, b1, b2 = 1 - s, s * (1 - r2), s * r2
    # include the vertices themselves once
    fv = Fw[rep]
    px = b0 * x[fv[:, 0]] + b1 * x[fv[:, 1]] + b2 * x[fv[:, 2]]
    py = b0 * y[fv[:, 0]] + b1 * y[fv[:, 1]] + b2 * y[fv[:, 2]]
    pz = b0 * z[fv[:, 0]] + b1 * z[fv[:, 1]] + b2 * z[fv[:, 2]]
    col = (b0[:, None] * vcol[fv[:, 0]] + b1[:, None] * vcol[fv[:, 1]] + b2[:, None] * vcol[fv[:, 2]])
    col = col * sh[rep][:, None]
    ix = np.floor(px).astype(np.int64)
    iy = np.floor(py).astype(np.int64)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    ix, iy, pz, col = ix[ok], iy[ok], pz[ok], col[ok]
    pix = iy * W + ix
    order = np.lexsort((pz, pix))
    pix_s = pix[order]
    first = np.ones(len(order), bool)
    first[1:] = pix_s[1:] != pix_s[:-1]
    sel = order[first]
    img = np.ones((H * W, 3))
    dep = np.full(H * W, np.nan)
    img[pix[sel]] = col[sel]
    dep[pix[sel]] = pz[sel]
    img = img.reshape(H, W, 3)
    dep = dep.reshape(H, W)
    # fill isolated holes (1px) inside objects with neighbour max colour
    empty = np.isnan(dep)
    if empty.any():
        from scipy import ndimage
        dfill = np.where(empty, np.inf, dep)
        nb = ndimage.minimum_filter(dfill, size=3)
        cnt = ndimage.uniform_filter((~empty).astype(float), size=3) * 9
        hole = empty & (cnt >= 5) & np.isfinite(nb)
        if hole.any():
            for c in range(3):
                ch = np.where(empty, 0, img[..., c])
                sm = ndimage.uniform_filter(ch, size=3) * 9 / np.maximum(cnt, 1)
                img[..., c] = np.where(hole, sm, img[..., c])
            dep = np.where(hole, nb, dep)
    # silhouettes: depth discontinuity or object edge (ignore tiny sampling holes)
    from scipy import ndimage
    empty = np.isnan(dep)
    occ = ndimage.binary_closing(~empty, structure=np.ones((3, 3)), iterations=1)
    small_hole = empty & occ
    if small_hole.any():
        # paint small holes with the nearest filled pixel
        idx = ndimage.distance_transform_edt(empty, return_distances=False, return_indices=True)
        img = np.where(small_hole[..., None], img[idx[0], idx[1]], img)
        dep = np.where(small_hole, dep[idx[0], idx[1]], dep)
    empty = np.isnan(dep)
    # back-surface pixels showing through sampling gaps of the front surface: replace by neighbours
    d = np.where(empty, 1e9, dep)
    med = ndimage.median_filter(d, size=3)
    thr0 = max(0.3, 4.0 / scale)
    outl = (~empty) & ((d - med) > thr0) & (med < 1e8)
    if outl.any():
        idx = ndimage.distance_transform_edt(outl | empty, return_distances=False, return_indices=True)
        fill = outl & ~empty
        img = np.where(fill[..., None], img[idx[0], idx[1]], img)
        dep = np.where(fill, dep[idx[0], idx[1]], dep)
    empty = np.isnan(dep)
    d = np.where(empty, 1e9, dep)
    edge = np.zeros_like(empty)
    thr = max(0.3, 4.0 / scale)  # um
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        nb = np.roll(np.roll(d, dy, 0), dx, 1)
        nbe = np.roll(np.roll(empty, dy, 0), dx, 1)
        edge |= (~empty) & ((nb - d) > thr) & ~nbe
        if scale >= 12.0:
            edge |= (~empty) & nbe
    img[edge] *= (0.25 if scale >= 12.0 else 0.55)
    if scale < 12.0:
        # coarse view: thicken thin neurites by one pixel so their colour stays readable
        grow = empty & ndimage.binary_dilation(~empty)
        if grow.any():
            idx = ndimage.distance_transform_edt(empty, return_distances=False, return_indices=True)
            img = np.where(grow[..., None], img[idx[0], idx[1]], img)
    return img, dep


def depth_colors(V, view, vmin=None, vmax=None):
    i, j, _ = VIEWS[view]
    k = 3 - i - j
    z = V[:, k] / 1000.0
    lo = np.percentile(z, 1) if vmin is None else vmin
    hi = np.percentile(z, 99) if vmax is None else vmax
    t = np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1)
    return cm.turbo(t)[:, :3] * 0.85 + 0.15, lo, hi


def value_colors(vals, vmin, vmax, cmap="turbo"):
    t = np.clip((np.asarray(vals, float) - vmin) / max(vmax - vmin, 1e-6), 0, 1)
    return plt.get_cmap(cmap)(t)[:, :3] * 0.85 + 0.15


RLOCK = threading.RLock()


def render(*a, **kw):
    """Thread-safe wrapper (matplotlib pyplot is not thread-safe)."""
    with RLOCK:
        return _render(*a, **kw)


def _render(V, F, view, title="", box=None, vcol=None, cbar=None, path=None, labels=None, markers=None,
           size_px=900, dpi=100, label_fs=10):
    """box: (center_nm, half_um) crop window, or None for the whole segment.
    vcol: per-vertex rgb (default grey). cbar: (cmap, vmin, vmax, label) for a colour bar.
    path: (K,3) nm polyline (black). labels: list of (pos_nm, text). markers: list of (pos_nm, text, color)."""
    i, j, name = VIEWS[view]
    k = 3 - i - j
    Vu = V / 1000.0
    if box is not None:
        c = np.asarray(box[0]) / 1000.0
        h = float(box[1])
        lo = np.array([c[i] - h, c[j] - h])
        hi = np.array([c[i] + h, c[j] + h])
        # keep only faces with a vertex inside the 3D box (+margin) so far-away parts do not occlude
        inside = np.all(np.abs(Vu - c[None]) <= h * 1.05, axis=1)
        Fm = F[inside[F].any(1)]
    else:
        mn, mx = Vu.min(0), Vu.max(0)
        pad = 0.03 * max(mx[i] - mn[i], mx[j] - mn[j]) + 0.5
        lo = np.array([mn[i] - pad, mn[j] - pad])
        hi = np.array([mx[i] + pad, mx[j] + pad])
        Fm = F
    if vcol is None:
        vcol = np.full((len(V), 3), 0.75)
    span = max(hi - lo)
    # square-ish canvas: use the larger span for scale
    W = size_px if (hi[0] - lo[0]) >= (hi[1] - lo[1]) else int(size_px * (hi[0] - lo[0]) / (hi[1] - lo[1]))
    W = max(W, 64)
    img, _ = raster(V, Fm, view, lo, hi, W, vcol)
    Hpx, Wpx = img.shape[:2]
    fig_w = Wpx / dpi + 1.6 + (0.9 if cbar else 0)
    fig_h = Hpx / dpi + 1.3
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    ax = fig.add_axes([0.9 / fig_w, 0.7 / fig_h, Wpx / dpi / fig_w, Hpx / dpi / fig_h])
    ax.imshow(np.clip(img, 0, 1), extent=[lo[0], hi[0], hi[1], lo[1]], interpolation="nearest")
    if path is not None and len(path):
        P = np.asarray(path) / 1000.0
        ax.plot(P[:, i], P[:, j], "-", color="black", lw=1.4, alpha=0.85)
        ax.plot(P[:, i], P[:, j], "-", color="white", lw=0.5, alpha=0.9)
    for p, t, col in (markers or []):
        p = np.asarray(p) / 1000.0
        ax.scatter([p[i]], [p[j]], s=170 if col != "black" else 100, marker="s", facecolors="none", edgecolors=col,
                   linewidths=2.2 if col != "black" else 1.6)
        ax.text(p[i], p[j], f" {t}", color=col, fontsize=12, fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.6) if col == "black" else None)
    for p, t in (labels or []):
        p = np.asarray(p) / 1000.0
        ax.scatter([p[i]], [p[j]], s=22, c="black", edgecolors="white", linewidths=0.6, zorder=5)
        ax.text(p[i], p[j], f"{t}", color="black", fontsize=label_fs, fontweight="bold", va="bottom",
                ha="left", zorder=6, bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.75))
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(hi[1], lo[1])
    st = _nice_step(span)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(st))
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(st))
    ax.grid(True, lw=0.4, alpha=0.35, color="0.3")
    ax.tick_params(labelsize=9, labeltop=True, labelright=True)
    ax.set_xlabel("xyz"[i] + " (µm)")
    ax.set_ylabel("xyz"[j] + " (µm)")
    ax.set_title((title + "  " if title else "") + name, fontsize=11)
    if cbar:
        cmap, vmin, vmax, lab = cbar
        cax = fig.add_axes([(0.9 + Wpx / dpi + 0.75) / fig_w, 0.7 / fig_h + 0.15 * Hpx / dpi / fig_h,
                            0.18 / fig_w, 0.7 * Hpx / dpi / fig_h])
        sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(vmin, vmax), cmap=cmap)
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label(lab)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return buf.getvalue()
