"""Matplotlib renderings of a segment (mesh vertices as points) for Claude."""
from __future__ import annotations

import io
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VIEWS = [(0, 1, "top view (x right, y down)"), (0, 2, "front view (x right, z down)"),
         (2, 1, "side view (z right, y down)")]
COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#ff7f00", "#984ea3", "#a65628", "#f781bf", "#17becf",
          "#bcbd22", "#7f7f7f"]
LETTERS = "ABCDEFGHIJ"


def _png(fig, dpi):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


def _sub(v, nmax):
    if len(v) <= nmax:
        return np.arange(len(v))
    rng = np.random.default_rng(0)
    return np.sort(rng.choice(len(v), nmax, replace=False))


def overview(vertices_nm, cands, title="", nmax=150000, extra=None):
    """cands: list of (label, pos_nm). extra: optional list of (pos_nm, text) markers in blue."""
    v = vertices_nm[_sub(vertices_nm, nmax)] / 1000.0
    fig, axes = plt.subplots(1, 3, figsize=(21, 7.5))
    for ax, (i, j, name) in zip(axes, VIEWS):
        ax.scatter(v[:, i], v[:, j], s=0.15, c="0.45", alpha=0.35, linewidths=0, rasterized=True)
        for lab, p in cands:
            p = np.asarray(p) / 1000.0
            ax.scatter([p[i]], [p[j]], s=90, facecolors="none", edgecolors="red", linewidths=1.6)
            ax.text(p[i], p[j], f" {lab}", color="red", fontsize=12, fontweight="bold",
                    va="bottom", ha="left")
        for p, t in (extra or []):
            p = np.asarray(p) / 1000.0
            ax.scatter([p[i]], [p[j]], s=120, marker="s", facecolors="none", edgecolors="blue",
                       linewidths=1.6)
            ax.text(p[i], p[j], f" {t}", color="blue", fontsize=11, va="top")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title(name)
        ax.set_xlabel("µm")
    fig.suptitle(title)
    fig.tight_layout()
    return _png(fig, 72)


def candidate_view(vertices_nm, vlab, center_nm, nbranch, title="", half_um=15.0, nmax=120000):
    """Two rows: whole segment coloured by branch of the junction, and a zoom (+-half_um).
    vlab: branch index per vertex (-2 junction, -1 ambiguous/loop)."""
    v = vertices_nm / 1000.0
    c = np.asarray(center_nm) / 1000.0
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    def draw(ax, sel, i, j, s):
        vv = v[sel]
        ll = vlab[sel]
        m = ll < 0
        ax.scatter(vv[m, i], vv[m, j], s=s, c="0.6", alpha=0.4, linewidths=0, rasterized=True)
        for b in range(nbranch):
            mb = ll == b
            if mb.any():
                ax.scatter(vv[mb, i], vv[mb, j], s=s, c=COLORS[b % len(COLORS)], alpha=0.5,
                           linewidths=0, rasterized=True)

    allsel = _sub(v, nmax)
    for ax, (i, j, name) in zip(axes[0], VIEWS):
        draw(ax, allsel, i, j, 0.3)
        ax.scatter([c[i]], [c[j]], s=250, facecolors="none", edgecolors="k", linewidths=2)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title("whole segment, " + name)
    box = np.all(np.abs(v - c[None]) <= half_um, axis=1)
    idx = np.nonzero(box)[0]
    if len(idx) > nmax:
        idx = idx[_sub(idx, nmax)]
    for ax, (i, j, name) in zip(axes[1], VIEWS):
        draw(ax, idx, i, j, 1.5)
        ax.scatter([c[i]], [c[j]], s=150, marker="+", c="k", linewidths=2)
        ax.set_xlim(c[i] - half_um, c[i] + half_um)
        ax.set_ylim(c[j] + half_um, c[j] - half_um)
        ax.set_aspect("equal")
        ax.set_title(f"zoom ±{half_um:.0f} µm, " + name)
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS[b % len(COLORS)],
                          label=f"branch {LETTERS[b]}") for b in range(min(nbranch, len(LETTERS)))]
    fig.legend(handles=handles, loc="upper right", fontsize=12)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    return _png(fig, 60)


def em_view(em_img, mask, title=""):
    """EM slice (2D uint8) with segment mask outline."""
    fig, ax = plt.subplots(1, 1, figsize=(7, 7))
    ax.imshow(em_img, cmap="gray", vmin=0, vmax=255)
    if mask is not None and mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors="yellow", linewidths=0.8)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    return _png(fig, 72)


def _nice_step(span):
    for s in (5, 10, 20, 25, 50, 100):
        if span / s <= 14:
            return s
    return 200


def projection(*a, **kw):
    import shade
    with shade.RLOCK:
        return _projection(*a, **kw)


def _projection(vertices_nm, view, title="", markers=None, nmax=150000, box=None, path=None,
               labels=None, size_in=10.0, dpi=80, depth=True, cvals=None, clabel="", cmap="turbo",
               vmin=None, vmax=None):
    """One projection with a labelled grid (um).
    markers: list of (pos_nm, text, color). path: (K,3) nm polyline drawn in orange.
    labels: list of (pos_nm, text) drawn as numbered red dots. box: (center_nm, half_um) crop."""
    i, j, name = VIEWS[view]
    v = vertices_nm / 1000.0
    if box is not None:
        c = np.asarray(box[0]) / 1000.0
        h = box[1]
        sel = np.all(np.abs(v - c[None]) <= h, axis=1)
        v = v[sel]
        if cvals is not None:
            cvals = np.asarray(cvals)[sel]
    sub = _sub(v, nmax)
    v = v[sub]
    if cvals is not None:
        cvals = np.asarray(cvals)[sub]
    fig, ax = plt.subplots(1, 1, figsize=(size_in, size_in))
    s = 0.25 if box is None else 1.2
    k = 3 - i - j
    if cvals is not None and len(v):
        sc = ax.scatter(v[:, i], v[:, j], s=s * 1.5, c=cvals, cmap=cmap, alpha=0.5, vmin=vmin, vmax=vmax,
                        linewidths=0, rasterized=True)
        cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.08)
        cb.set_label(clabel)
        cb.solids.set_alpha(1)
    elif depth and len(v):
        sc = ax.scatter(v[:, i], v[:, j], s=s * 1.5, c=v[:, k], cmap="turbo", alpha=0.45,
                        linewidths=0, rasterized=True)
        cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.08)
        cb.set_label("depth: " + "xyz"[k] + " (µm)")
        cb.solids.set_alpha(1)
    else:
        ax.scatter(v[:, i], v[:, j], s=s, c="0.35", alpha=0.35, linewidths=0, rasterized=True)
    if path is not None and len(path):
        P = np.asarray(path) / 1000.0
        ax.plot(P[:, i], P[:, j], "-", color="black", lw=1.6, alpha=0.9)
    for p, t, col in (markers or []):
        p = np.asarray(p) / 1000.0
        ax.scatter([p[i]], [p[j]], s=160, marker="s", facecolors="none", edgecolors=col, linewidths=2)
        ax.text(p[i], p[j], f" {t}", color=col, fontsize=12, fontweight="bold", va="top")
    for p, t in (labels or []):
        p = np.asarray(p) / 1000.0
        ax.scatter([p[i]], [p[j]], s=30, c="black")
        ax.text(p[i], p[j], f"{t}", color="black", fontsize=11, fontweight="bold", va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    if box is not None:
        c = np.asarray(box[0]) / 1000.0
        h = box[1]
        ax.set_xlim(c[i] - h, c[i] + h)
        ax.set_ylim(c[j] - h, c[j] + h)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    xl, yl = ax.get_xlim(), ax.get_ylim()
    st = _nice_step(max(abs(xl[1] - xl[0]), abs(yl[1] - yl[0])))
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(st))
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(st))
    ax.grid(True, lw=0.5, alpha=0.6)
    ax.tick_params(labelsize=10, labeltop=True, labelright=True)
    ax.set_xlabel("xyz"[i] + " (µm)")
    ax.set_ylabel("xyz"[j] + " (µm)")
    ax.set_title((title + "  " if title else "") + name)
    fig.tight_layout()
    return _png(fig, dpi)


def partition_view(vertices_nm, vcol, center_nm, title="", half_um=12.0, nmax=100000):
    """vcol: per-vertex code 0 red (F side), 1 blue (M side), 2 green (side branch at junction),
    -1 grey. Panels: whole top, whole front, zoom top, zoom front."""
    cols = {0: "#e41a1c", 1: "#377eb8", 2: "#2ca02c", -1: "0.7"}
    v = vertices_nm / 1000.0
    c = np.asarray(center_nm) / 1000.0
    fig, axes = plt.subplots(1, 4, figsize=(24, 6.5))
    sel_all = _sub(v, nmax)
    box = np.nonzero(np.all(np.abs(v - c[None]) <= half_um, axis=1))[0]
    if len(box) > nmax:
        box = box[_sub(box, nmax)]
    for ax, (sel, view, zoom) in zip(axes, [(sel_all, 0, False), (sel_all, 1, False), (box, 0, True),
                                            (box, 1, True)]):
        i, j, name = VIEWS[view]
        vv, cc = v[sel], vcol[sel]
        for code in (-1, 1, 0, 2):
            m = cc == code
            if m.any():
                ax.scatter(vv[m, i], vv[m, j], s=(1.5 if zoom else 0.3), c=cols[code], alpha=0.5,
                           linewidths=0, rasterized=True)
        if zoom:
            ax.scatter([c[i]], [c[j]], s=200, marker="+", c="k", linewidths=2)
            ax.set_xlim(c[i] - half_um, c[i] + half_um)
            ax.set_ylim(c[j] - half_um, c[j] + half_um)
        else:
            ax.scatter([c[i]], [c[j]], s=300, facecolors="none", edgecolors="k", linewidths=2)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title(("zoom ±%d µm, " % half_um if zoom else "whole, ") + name, fontsize=10)
        ax.tick_params(labelsize=8)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return _png(fig, 55)
