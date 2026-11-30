"""1-segment tasks: find a false merge with Claude looking at rendered meshes (coarse-to-fine).

Stage 1 (overview): whole mesh projected along z and y, labelled um grid -> Claude names the foreign
          part and the junction where it joins (x, y, z um) + confidence.
Stage 2 (zoom): 24 um box around that junction, three projections -> Claude refines the junction.
Stage 3 (arms): mesh around the refined junction is cut into "arms" (components of the mesh within
          5 um after removing a 1 um ball at the junction), coloured and numbered -> Claude says which
          arms are the foreign part. Sources = points on foreign arms ~1.5 um from the junction,
          sinks = points on the other arms.
"""
import base64
import io
import json
import os
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import geom

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "claude-opus-5-5"
_PROMPTS = {}


def prompt(name):
    if name not in _PROMPTS:
        _PROMPTS[name] = open(os.path.join(HERE, name)).read()
    return _PROMPTS[name]


# ----------------------------------------------------------------------------------------- mesh
def load_mesh(world, root):
    m = world.mesh(int(root))
    v = np.asarray(m.vertices_nm_xyz, dtype=np.float64)
    f = np.asarray(m.faces, dtype=np.int64)
    # merge duplicate vertices along chunk boundaries (quantize to 1 nm)
    q = np.round(v).astype(np.int64)
    uq, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.ravel()
    return uq.astype(np.float64), inv[f]


def adjacency(nv, f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(nv, nv)).tocsr()


def sub_components(A, idx):
    """Connected components of the vertex subset idx (array of vertex ids)."""
    S = A[idx][:, idx]
    k, lab = connected_components(S, directed=False)
    return k, lab


# ------------------------------------------------------------------------------------- rendering
COLORS = [(230, 25, 75), (0, 130, 200), (245, 130, 48), (60, 180, 75), (145, 30, 180),
          (240, 50, 230), (128, 128, 0), (0, 128, 128), (170, 110, 40), (128, 0, 0)]


def proj_image(v, ax, lo, hi, size=800, colors=None, marks=(), grid_um=None, labels=(),
               shade_depth=True):
    """Depth-shaded projection of points v (nm) on axes ax=(i, j); labelled um grid."""
    import matplotlib.cm as cm
    i, j = ax
    d = 3 - i - j
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    span = max(hi[i] - lo[i], hi[j] - lo[j]) * 1.04
    ci, cj = (lo[i] + hi[i]) / 2, (lo[j] + hi[j]) / 2
    s = size / span
    W = H = size
    px = np.floor((v[:, i] - ci) * s + W / 2).astype(np.int64)
    py = np.floor((v[:, j] - cj) * s + H / 2).astype(np.int64)
    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    dn = (v[:, d] - lo[d]) / max(hi[d] - lo[d], 1.0)
    flat = py[ok] * W + px[ok]
    dd = dn[ok]
    order = np.argsort(-dd)  # far first; near overwrite
    flat, dd = flat[order], dd[order]
    img = np.full((H * W, 3), 255, np.uint8)
    if colors is None:
        col = (cm.viridis(np.clip(dd, 0, 1))[:, :3] * 210).astype(np.uint8)
    else:
        c = np.asarray(colors, np.float64)[ok][order]
        shade = (1.0 - 0.45 * np.clip(dd, 0, 1))[:, None] if shade_depth else 1.0
        col = np.clip(c * shade, 0, 255).astype(np.uint8)
    img[flat] = col
    im = Image.fromarray(img.reshape(H, W, 3))
    dr = ImageDraw.Draw(im)
    font = ImageFont.load_default()
    if grid_um is None:
        g = span / 1000 / 8
        grid_um = min([0.5, 1, 2, 5, 10, 20, 50, 100], key=lambda x: abs(x - g))
    names = "xyz"
    for axis, cc, horiz in ((i, ci, False), (j, cj, True)):
        a0, a1 = cc - span / 2, cc + span / 2
        t = np.ceil(a0 / 1000 / grid_um) * grid_um
        while t * 1000 < a1:
            p = (t * 1000 - cc) * s + (W / 2 if not horiz else H / 2)
            if horiz:
                dr.line([(0, p), (W, p)], fill=(255, 160, 160), width=1)
                dr.text((2, p + 1), f"{names[axis]}={t:g}", fill=(200, 0, 0), font=font)
            else:
                dr.line([(p, 0), (p, H)], fill=(255, 160, 160), width=1)
                dr.text((p + 2, 2), f"{names[axis]}={t:g}", fill=(200, 0, 0), font=font)
            t += grid_um
    for pt, lab, color in marks:
        x = (pt[i] - ci) * s + W / 2
        y = (pt[j] - cj) * s + H / 2
        dr.ellipse([x - 7, y - 7, x + 7, y + 7], outline=color, width=2)
        if lab:
            dr.text((x + 9, y - 9), lab, fill=color, font=font)
    for pt, lab, color in labels:
        x = (pt[i] - ci) * s + W / 2
        y = (pt[j] - cj) * s + H / 2
        dr.rectangle([x - 2, y - 7, x + 8 * len(lab) + 2, y + 7], fill=(255, 255, 255), outline=color)
        dr.text((x + 1, y - 6), lab, fill=color, font=font)
    return im


def surface_samples(v, f, lo, hi, step_nm, max_pts=3_000_000, rng=None):
    """Points sampled on the triangles inside [lo, hi] (about one per step_nm^2), with unit normals
    and the face index of each sample."""
    rng = rng or np.random.default_rng(0)
    c = v[f].mean(1)
    sel = np.where(np.all((c >= lo) & (c <= hi), axis=1))[0]
    if len(sel) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), sel
    a, b, cc = v[f[sel, 0]], v[f[sel, 1]], v[f[sel, 2]]
    n = np.cross(b - a, cc - a)
    area = np.linalg.norm(n, axis=1) / 2
    n = n / np.maximum(2 * area, 1e-9)[:, None]
    k = np.maximum(1, np.round(area / step_nm ** 2)).astype(np.int64)
    if k.sum() > max_pts:
        k = np.maximum(1, (k * max_pts / k.sum()).astype(np.int64))
    rep = np.repeat(np.arange(len(sel)), k)
    r1, r2 = rng.random(len(rep)), rng.random(len(rep))
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    pts = a[rep] + r1[:, None] * (b[rep] - a[rep]) + r2[:, None] * (cc[rep] - a[rep])
    return pts, n[rep], sel[rep]


def shaded_image(pts, nrm, ax, lo, hi, size=700, base=None, marks=(), labels=()):
    """Lambert-shaded splat rendering of surface samples (light from the viewer)."""
    i, j = ax
    d = 3 - i - j
    lam = 0.35 + 0.65 * np.abs(nrm[:, d])
    if base is None:
        import matplotlib.cm as cm
        dn = (pts[:, d] - lo[d]) / max(hi[d] - lo[d], 1.0)
        base = cm.viridis(np.clip(dn, 0, 1))[:, :3] * 255
    cols = np.clip(np.asarray(base, float) * lam[:, None], 0, 255)
    return proj_image(pts, ax, lo, hi, size=size, colors=cols, marks=marks, labels=labels,
                      shade_depth=False)


def png(im):
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


_DBG = {"n": 0}


def img_block(b):
    d = os.environ.get("SPLIT_DEBUG")
    if d:
        _DBG["n"] += 1
        open(os.path.join(d, f"img{_DBG['n']:02d}.png"), "wb").write(b)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.b64encode(b).decode()}}


# ------------------------------------------------------------------------------------------ LLM
def ask(llm, system_name, content, log, max_tokens=3000, effort="low"):
    try:
        msg = llm.messages.create(
            model=MODEL, max_tokens=max_tokens, output_config={"effort": effort},
            system=[{"type": "text", "text": prompt(system_name), "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": content}])
        txt = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        u = msg.usage
        log(f"llm[{system_name}] {txt.strip()[:400]} | in={u.input_tokens} cr={u.cache_read_input_tokens} "
            f"cw={u.cache_creation_input_tokens} out={u.output_tokens}")
        m = re.search(r"\{.*\}", txt, re.S)
        return json.loads(m.group(0)) if m else None
    except Exception as e:
        log(f"llm error {e!r}"[:300])
        return None


def _num_list(x):
    try:
        return [float(t) for t in x][:3] if x is not None and len(x) == 3 else None
    except Exception:
        return None


# ------------------------------------------------------------------------------------- pipeline
def stage1(llm, v, log):
    lo, hi = v.min(0), v.max(0)
    sub = v if len(v) < 400000 else v[np.random.default_rng(0).choice(len(v), 400000, replace=False)]
    i1 = proj_image(sub, (0, 1), lo, hi, size=900)
    i2 = proj_image(sub, (0, 2), lo, hi, size=900)
    content = [{"type": "text", "text": "Image 1 (projection along z: x right, y down):"}, img_block(png(i1)),
               {"type": "text", "text": "Image 2 (projection along y: x right, z down):"}, img_block(png(i2)),
               {"type": "text", "text": "Answer with the JSON only."}]
    return ask(llm, "prompt_split1.txt", content, log)


def stage2(llm, v, f, j1, desc, log, half=12000.0):
    c = np.asarray(j1, float)
    lo, hi = c - half, c + half
    pts, nrm, _ = surface_samples(v, f, lo, hi, step_nm=2 * half / 700 * 0.8)
    if len(pts) < 50:
        return None
    mk = [(c, "J?", (255, 0, 0))]
    ims = [shaded_image(pts, nrm, ax, lo, hi, size=700, marks=mk) for ax in ((0, 1), (0, 2), (2, 1))]
    content = [{"type": "text", "text": f"Foreign part named in the overview: {desc}\n"
                                        f"Overview junction estimate (red circle J?): "
                                        f"[{c[0]/1000:.1f}, {c[1]/1000:.1f}, {c[2]/1000:.1f}] um."},
               {"type": "text", "text": "Image 1 (along z: x right, y down):"}, img_block(png(ims[0])),
               {"type": "text", "text": "Image 2 (along y: x right, z down):"}, img_block(png(ims[1])),
               {"type": "text", "text": "Image 3 (along x: z right, y down):"}, img_block(png(ims[2])),
               {"type": "text", "text": "Answer with the JSON only."}]
    return ask(llm, "prompt_split2.txt", content, log)


def arms_at(v, A, tree, j, r_in=1000.0, r_out=5000.0, min_n=15):
    """Arms of the mesh around junction j. Returns (arms list of vertex-index arrays, ball idx)."""
    j = np.asarray(j, float)
    ball = np.asarray(tree.query_ball_point(j, r_out), dtype=np.int64)
    if len(ball) < 20:
        return [], ball
    k, lab = sub_components(A, ball)
    d = np.linalg.norm(v[ball] - j, axis=1)
    # component(s) passing near the junction
    near = np.unique(lab[d < max(r_in, d.min() + 300)])
    keep = np.isin(lab, near)
    ball, d = ball[keep], d[keep]
    outer = ball[d >= r_in]
    if len(outer) == 0:
        return [], ball
    k2, lab2 = sub_components(A, outer)
    arms = []
    dout = np.linalg.norm(v[outer] - j, axis=1)
    for c in range(k2):
        mm = lab2 == c
        if mm.sum() >= min_n and dout[mm].max() >= 2000:
            arms.append(outer[mm])
    arms.sort(key=lambda a: -len(a))
    return arms[:8], ball


def arm_point(v, arm, j, r=None):
    """A vertex of the arm about r from j (closest to the arm's axis direction)."""
    d = np.linalg.norm(v[arm] - j, axis=1)
    if r is None:
        r = d.min() + 600.0
    sel = arm[np.abs(d - r) < 400]
    if len(sel) == 0:
        sel = arm[np.argsort(np.abs(d - r))[:20]]
    cen = v[sel].mean(0)
    return v[sel[np.argmin(np.linalg.norm(v[sel] - cen, axis=1))]], cen


def stage3(llm, v, f, arms, ball, j2, desc, log, half=6000.0):
    j2 = np.asarray(j2, float)
    lo, hi = j2 - half, j2 + half
    vcol = np.full((len(v), 3), 175.0)
    for k, a in enumerate(arms):
        vcol[a] = COLORS[k % len(COLORS)]
    pts, nrm, fi = surface_samples(v, f, lo, hi, step_nm=2 * half / 700 * 0.8)
    if len(pts) < 50:
        return None
    base = vcol[f[fi, 0]]
    labels = []
    for k, a in enumerate(arms):
        d = np.linalg.norm(v[a] - j2, axis=1)
        far = v[a][d > np.percentile(d, 70)].mean(0)
        labels.append((far, str(k + 1), tuple(int(c * 0.7) for c in COLORS[k % len(COLORS)])))
    mk = [(j2, "", (0, 0, 0))]
    ims = [shaded_image(pts, nrm, ax, lo, hi, size=700, base=base, marks=mk, labels=labels)
           for ax in ((0, 1), (0, 2), (2, 1))]
    content = [{"type": "text", "text": f"Foreign part named in the overview: {desc}\n"
                                        f"Junction (black circle): [{j2[0]/1000:.2f}, {j2[1]/1000:.2f}, "
                                        f"{j2[2]/1000:.2f}] um. Arms leaving the junction: "
                                        f"{', '.join(str(k + 1) for k in range(len(arms)))} "
                                        f"(grey = other parts of the segment, not touching the junction "
                                        f"within 5 um)."},
               {"type": "text", "text": "Image 1 (along z: x right, y down):"}, img_block(png(ims[0])),
               {"type": "text", "text": "Image 2 (along y: x right, z down):"}, img_block(png(ims[1])),
               {"type": "text", "text": "Image 3 (along x: z right, y down):"}, img_block(png(ims[2])),
               {"type": "text", "text": "Answer with the JSON only."}]
    return ask(llm, "prompt_split3.txt", content, log)


def split_task(world, llm, root, log, limits=None, min_conf=0.0):
    info = {}
    v, f = load_mesh(world, root)
    info["nv"] = len(v)
    r1 = stage1(llm, v, log)
    if not r1:
        return None, info
    j1 = _num_list(r1.get("junction_um"))
    conf = float(r1.get("confidence", 0) or 0)
    desc = str(r1.get("foreign_part", ""))[:300]
    info["s1"] = {"j": j1, "conf": conf}
    if j1 is None or conf < min_conf:
        return None, info
    j1 = np.asarray(j1) * 1000.0
    tree = cKDTree(v)
    # snap the estimate to the nearest mesh vertex (projections may misplace depth)
    r2 = stage2(llm, v, f, j1, desc, log)
    j2 = _num_list(r2.get("junction_um")) if r2 else None
    j2 = np.asarray(j2) * 1000.0 if j2 is not None else j1
    if r2 is not None and r2.get("foreign_visible") is False:
        info["s2"] = "not_visible"
        return None, info
    dd, ii = tree.query(j2)
    info["s2"] = {"j": (j2 / 1000).round(2).tolist(), "snap_nm": round(float(dd))}
    j2 = v[ii] if dd > 1500 else j2
    A = adjacency(len(v), f)
    arms = []
    for r_in in (1000.0, 2000.0, 3000.0):
        arms, ball = arms_at(v, A, tree, j2, r_in=r_in, r_out=r_in + 4000.0)
        if len(arms) >= 2:
            break
    info["narms"] = len(arms)
    if len(arms) < 2:
        return None, info
    r3 = stage3(llm, v, f, arms, ball, j2, desc, log)
    if not r3:
        return None, info
    try:
        fa, ma = int(r3.get("foreign_arm")) - 1, int(r3.get("main_arm")) - 1
    except Exception:
        return None, info
    info["s3"] = {"foreign": fa, "main": ma, "conf": r3.get("confidence")}
    if fa == ma or not (0 <= fa < len(arms)) or not (0 <= ma < len(arms)):
        return None, info
    pts = []
    for k in (fa, ma):
        p, _ = arm_point(v, arms[k], j2)
        s = geom.snap_to_segment(world, root, p, half=(400, 400, 120))
        if s is None:
            return None, info
        pts.append([float(x) for x in s])
    src, snk = [pts[0]], [pts[1]]
    info["conf"] = conf
    return {"sources": src, "sinks": snk, "conf": conf,
            "conf3": float(r3.get("confidence", 0) or 0)}, info
