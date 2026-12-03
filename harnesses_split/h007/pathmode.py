"""Path mode: Claude (3 parallel samples) names a foreign point F, a main point M and a merge estimate X
on overview projections; the cut must lie on the skeleton path F->M. Claude then picks the cut on that
path in a +-15 um zoom (labels every 2 um) and refines it in a +-5 um zoom (labels every 0.75 um)."""
from __future__ import annotations

import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import geometry as geo
import place
import render
import shade
from prompts import P_JTOUR, P_STEP1, P_STEP2, P_STEP3, P_STEP2G, P_STEP3G, P_STEP25G, P_JUDGE, P_JUDGE_LOCAL
import meshpath

OFFSET_NM = 2000.0
N_STEP2 = 3
N_STEP1 = 3
MULTI = True
N_HYP = 3
N_JUDGE = 3
JUDGE_LOCAL = True


def _H():
    import harness
    return harness


def _xyz(v):
    try:
        a = np.asarray([float(x) for x in v][:3]) * 1000.0
        return a if a.shape == (3,) and np.all(np.isfinite(a)) else None
    except Exception:  # noqa: BLE001
        return None


def _point_at(P, cum, k, delta):
    """Point on polyline P at cumulative distance cum[k] + delta."""
    t = np.clip(cum[k] + delta, 0, cum[-1])
    j = int(np.searchsorted(cum, t))
    j = min(max(j, 0), len(P) - 1)
    return P[j]


OFFSETS_NM = (2000.0, 2500.0, 3000.0, 3500.0, 4000.0, 5000.0)
MAX_ASYM_NM = 1500.0
MID_SLACK_NM = 300.0


def _pair_points(world, root, P, cum, k, log):
    """Source/sink on the path around the cut (v13; v12 used symmetric pairs up to 3.5 um). Each side is
    snapped at every offset in OFFSETS_NM; among all (d_F, d_M) pairs with |d_F - d_M| <= MAX_ASYM_NM whose
    snapped midpoint is at most MID_SLACK_NM farther from the cut point than the 2 um pair's (h004's pair),
    the one with the largest min(d_F, d_M) is used (ties: smaller midpoint error). The side check needs
    FlyWire's real cut surface between the two points while the hit radius only checks the midpoint, so a
    wider pair brackets more often at the same midpoint."""
    c = P[k]
    A, B = {}, {}
    for d in OFFSETS_NM:
        ra = place.snap(world, root, _point_at(P, cum, k, -d), log=log)
        rb = place.snap(world, root, _point_at(P, cum, k, d), log=log)
        if ra is not None:
            A[d] = np.asarray(ra[0], float)
        if rb is not None:
            B[d] = np.asarray(rb[0], float)
    if not A or not B:
        return None
    pairs = []
    for da, pa in A.items():
        for db, pb in B.items():
            if abs(da - db) > MAX_ASYM_NM:
                continue
            pairs.append((min(da, db), float(np.linalg.norm((pa + pb) / 2 - c)), da, db))
    if not pairs:
        return None
    base = [p for p in pairs if p[2] == p[3] == OFFSETS_NM[0]]
    ref = base[0][1] if base else min(p[1] for p in pairs)
    ok = [p for p in pairs if p[1] <= ref + MID_SLACK_NM] or pairs
    best = max(ok, key=lambda p: (p[0], -p[1]))
    log(f"pair offsets F {best[2]/1000:.1f}um / M {best[3]/1000:.1f}um, midpoint {best[1]/1000:.2f}um from cut "
        f"(2um pair: {ref/1000:.2f})")
    return [float(x) for x in A[best[2]]], [float(x) for x in B[best[3]]]


JUNC_MAX_MOVE_NM = 25000.0
_JUNC = []


def _junc_pos(junc, name, X, log):
    """v13: step 1 may name one of the marked junctions as its merge point; its exact position replaces
    the merge estimate read off the grid (unless it is far from that estimate: then it was a misreading)."""
    try:
        if name is None or not junc:
            return X
        i = int(str(name).strip().upper().lstrip("J"))
        if not 0 <= i < len(junc):
            return X
        p = np.asarray(junc[i], float)
        if X is not None and np.linalg.norm(p - X) > JUNC_MAX_MOVE_NM:
            log(f"junction J{i} {np.linalg.norm(p - X)/1000:.0f}um from the merge estimate: keep the estimate")
            return X
        return p
    except Exception:  # noqa: BLE001
        return X


def step1(llm, V, jt, somas, log):
    """Returns list of (text, F, M, X) samples (valid ones only)."""
    H = _H()
    markers = [(p, f"thick r={r/1000:.1f}", "blue") for p, r in somas[:3]]
    junc = list(getattr(jt, "junc", None) or []) if JUNC_MARKERS else []
    _JUNC[:] = junc
    markers += [(p, f"J{i}", "black") for i, p in enumerate(junc)]
    FF = getattr(jt, "faces", None)
    if FF is not None:
        ov = []
        for k in range(3):
            col, lo, hi = shade.depth_colors(V, k)
            ov.append(shade.render(V, FF, k, title="whole segment", vcol=col, markers=markers,
                                   cbar=("turbo", lo, hi, "depth: " + "xyz"[3 - shade.VIEWS[k][0] - shade.VIEWS[k][1]] + " (µm)")))
    else:
        ov = [render.projection(V, k, title="whole segment", markers=markers) for k in range(3)]
    for k, png in enumerate(ov):
        H._save(png, f"ov{k}.png")
    stats = (f"Skeleton cable length ~{jt.total/1000:.0f} um; bounding box "
             f"{np.round(V.min(0)/1000).astype(int).tolist()} to "
             f"{np.round(V.max(0)/1000).astype(int).tolist()} um. "
             "Blue squares mark the thickest places (possible somata): "
             + (", ".join(f"({p[0]/1000:.0f},{p[1]/1000:.0f},{p[2]/1000:.0f}) r={r/1000:.1f}um"
                          for p, r in somas[:3]) or "none found") + "."
             + (" Black squares J0-J%d mark the %d largest branch points of the skeleton (places where three or "
                "more long branches meet; J0 has the largest third branch): " % (len(junc) - 1, len(junc))
                + ", ".join(f"J{i} ({p[0]/1000:.0f},{p[1]/1000:.0f},{p[2]/1000:.0f})" for i, p in enumerate(junc))
                + "." if junc else ""))
    c1 = [{"type": "text", "text": P_STEP1.format(stats=stats)}] + [H._img(p) for p in ov]

    def one(_):
        try:
            t = H.ask(llm, c1, log, max_tokens=6000, effort="medium")
        except Exception:  # noqa: BLE001
            log("step1 call failed", traceback.format_exc())
            return None
        j = H._parse_json(t) or {}
        F, M, X = _xyz(j.get("foreign_point", [])), _xyz(j.get("main_point", [])), _xyz(j.get("merge_point", []))
        X = _junc_pos(junc, j.get("merge_junction"), X, log)
        if F is None or M is None:
            return None
        aF, aM, aX = (_xyz(j.get("alt_foreign_point", [])), _xyz(j.get("alt_main_point", [])),
                      _xyz(j.get("alt_merge_point", [])))
        alt = None
        if aF is not None and aM is not None:
            aX = _junc_pos(junc, j.get("alt_merge_junction"), aX, log)
            alt = (aF, aM, aX if aX is not None else (aF + aM) / 2)
        return t, F, M, (X if X is not None else (F + M) / 2), alt

    c1[-1] = dict(c1[-1], cache_control={"type": "ephemeral"})
    return [r for r in _samples(one, N_STEP1) if r is not None]


def _labels(P, cum, center, half_nm, step_nm, must=None):
    idx = []
    t = 0.0
    while t <= cum[-1]:
        k = min(int(np.searchsorted(cum, t)), len(P) - 1)
        if np.all(np.abs(P[k] - center) <= half_nm * 0.95) and (not idx or idx[-1] != k):
            idx.append(k)
        t += step_nm
    if must is not None and must not in idx:
        idx.append(must)
        idx.sort()
    return idx


def _prepare(V, P, cum, center_k, half_um, step_um, whole):
    lab_idx = _labels(P, cum, P[center_k], half_um * 1000, step_um * 1000, must=center_k)
    labels = [(P[k], str(n)) for n, k in enumerate(lab_idx)]
    mk = [(P[0], "F", "magenta"), (P[-1], "M", "saddlebrown")]
    imgs = []
    if whole:
        imgs.append(render.projection(V, 0, title="whole segment with F->M path", path=P, markers=mk,
                                      size_in=7.0))
    imgs += [render.projection(V, v, title=f"zoom ±{half_um:g} µm on F->M path", box=(P[center_k], half_um),
                               path=P, labels=labels, markers=mk, size_in=9.0, nmax=200000) for v in range(3)]
    return lab_idx, imgs


def _ask_label(llm, lab_idx, imgs, center_k, half_um, step_um, prompt, fmt, log, tag):
    H = _H()
    default = lab_idx.index(center_k)
    txt = prompt.format(n=len(lab_idx), default=default, half=f"{half_um:g}", step=f"{step_um:g}", **fmt)
    k = center_k
    try:
        t = H.ask(llm, [{"type": "text", "text": txt}] + [H._img(p) for p in imgs], log,
                  max_tokens=4000, effort="medium")
        j = H._parse_json(t) or {}
        v = int(j.get("cut_label", default))
        if 0 <= v < len(lab_idx):
            k = lab_idx[v]
    except Exception:  # noqa: BLE001
        log(f"{tag} failed", traceback.format_exc())
    return k


def _choose_label(llm, V, P, cum, center_k, half_um, step_um, prompt, fmt, log, tag, whole=True, n=1):
    """n parallel samples on the same images; returns the path index at the median path distance."""
    H = _H()
    lab_idx, imgs = _prepare(V, P, cum, center_k, half_um, step_um, whole)
    for i, png in enumerate(imgs):
        H._save(png, f"{tag}{i}.png")
    if n == 1:
        return _ask_label(llm, lab_idx, imgs, center_k, half_um, step_um, prompt, fmt, log, tag)
    with ThreadPoolExecutor(n) as ex:
        ks = list(ex.map(lambda i: _ask_label(llm, lab_idx, imgs, center_k, half_um, step_um, prompt,
                                              fmt, log, tag), range(n)))
    ds = sorted(float(cum[x]) for x in ks)
    dmed = ds[len(ds) // 2]
    log(f"{tag} samples at {[round(d / 1000, 1) for d in ds]} um from F")
    return int(np.argmin(np.abs(cum - dmed)))


def _path_mode(root, world, llm, V, skel, jt, somas, log):
    import networkx as nx
    samples = step1(llm, V, jt, somas, log)
    log(f"{len(samples)} valid step-1 samples")
    if not samples:
        return None
    # off-path distance of each sample's merge estimate from its own F->M skeleton path
    off = []
    for _, F_, M_, X_, _a in samples:
        try:
            pp = nx.shortest_path(skel.G, geo.nearest_node(skel, F_), geo.nearest_node(skel, M_), weight="w")
            off.append(float(np.min(np.linalg.norm(skel.nodes_nm[pp] - X_[None], axis=1))))
        except Exception:  # noqa: BLE001
            off.append(1e9)
    log(f"step-1 merge estimates off own path: {[round(o / 1000, 1) for o in off]} um")
    ok = [i for i, o in enumerate(off) if o < 8000] or list(range(len(samples)))
    Xs = np.array([samples[i][3] for i in ok])
    med = ok[int(np.argmin([np.linalg.norm(Xs - x[None], axis=1).sum() for x in Xs]))]
    t1, F, M, X, _alt = samples[med]
    log(f"consensus sample {med}: F={np.round(F/1000).tolist()} M={np.round(M/1000).tolist()} "
        f"X={np.round(X/1000).tolist()}; X spread "
        f"{[round(float(np.linalg.norm(x - X))/1000, 1) for x in Xs]} um")
    mg = getattr(skel, "mg", None)
    if mg is not None and getattr(jt, "faces", None) is not None and MULTI:
        try:
            res = multi_hypothesis(root, world, llm, V, mg, samples, med, log, FF=jt.faces,
                                   junc=list(getattr(jt, "junc", None) or []))
            if res is not None:
                return res
        except Exception:  # noqa: BLE001
            log("multi-hypothesis mode failed", traceback.format_exc())
    if mg is not None:
        try:
            res = mesh_path_mode(root, world, llm, V, mg, F, M, t1, log, FF=getattr(jt, 'faces', None))
            if res is not None:
                return res
        except Exception:  # noqa: BLE001
            log("mesh path mode failed", traceback.format_exc())
    nF, nM = geo.nearest_node(skel, F), geo.nearest_node(skel, M)
    if nF == nM:
        log("F and M snap to same node")
        return None
    path = nx.shortest_path(skel.G, nF, nM, weight="w")
    P = skel.nodes_nm[path]
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    kx = int(np.argmin(np.linalg.norm(P - X[None], axis=1)))
    log(f"path F->M {len(path)} nodes {cum[-1]/1000:.0f}um; merge estimate "
        f"{np.linalg.norm(P[kx]-X)/1000:.1f}um off path at {cum[kx]/1000:.1f}um from F")
    k = _choose_label(llm, V, P, cum, kx, 15.0, 2.0, P_STEP2, {"prev": t1[-1500:]}, log, "zoom",
                      n=N_STEP2)
    log(f"step2 cut at {cum[k]/1000:.1f}um from F")
    k = _choose_label(llm, V, P, cum, k, 5.0, 0.75, P_STEP3, {}, log, "fine", whole=False)
    log(f"step3 cut at {cum[k]/1000:.1f}um from F pos {np.round(P[k]).tolist()}")
    pts = _pair_points(world, root, P, cum, k, log) or [None, None]
    if pts[0] is None or pts[1] is None:
        log("snap failed in path mode")
        return None
    return {"decision_version": "1", "action": "split", "sources_nm_xyz": [pts[0]],
            "sinks_nm_xyz": [pts[1]], "notes": f"path mode cut {cum[k]/1000:.1f}um from F"}


# ---------------------------------------------------------------- v8: mesh-graph path + attachment colouring
N_STEP2G = 3
N_STEP3G = 3


def _whole_labels(cum, step):
    idx, t = [], 0.0
    while t <= cum[-1] + 1e-6:
        k = min(int(np.searchsorted(cum, t)), len(cum) - 1)
        if not idx or idx[-1] != k:
            idx.append(k)
        t += step
    if idx[-1] != len(cum) - 1 and cum[-1] - cum[idx[-1]] > 0.4 * step:
        idx.append(len(cum) - 1)
    return idx


def _samples(fn, n):
    """First sample alone (writes the prompt cache: same images for every sample), the rest in parallel
    (they read the cache)."""
    out = [fn(0)]
    if n > 1:
        with ThreadPoolExecutor(n - 1) as ex:
            out += list(ex.map(fn, range(1, n)))
    return out


def _ask_many(llm, txt, imgs, n, log, tag, effort="medium"):
    H = _H()
    content = [{"type": "text", "text": txt}] + [H._img(p) for p in imgs]
    if n > 1:
        content[-1] = dict(content[-1], cache_control={"type": "ephemeral"})

    def one(_):
        try:
            t = H.ask(llm, content, log, max_tokens=4000, effort=effort)
            j = H._parse_json(t) or {}
            return int(j.get("cut_label"))
        except Exception:  # noqa: BLE001
            log(f"{tag} call failed", traceback.format_exc())
            return None
    return [v for v in _samples(one, n) if v is not None]


def _median_k(cum, ks):
    ds = sorted(float(cum[x]) for x in ks)
    dmed = ds[len(ds) // 2]
    return int(np.argmin(np.abs(cum - dmed))), ds


def _att_imgs(V, FF, inv, cv, P, labels, mk, title, box=None, vmin=None, vmax=None, depth_view=None,
              size_px=900):
    """Shaded renders coloured by attachment position (cv per dedup vertex, mapped by inv)."""
    cvr = cv[inv]
    lo = float(np.min(cv)) if vmin is None else vmin
    hi = float(np.max(cv)) if vmax is None else vmax
    col = shade.value_colors(cvr, lo, hi)
    out = [shade.render(V, FF, v, title=title, box=box, vcol=col, path=P, labels=labels, markers=mk,
                        cbar=("turbo", lo, hi, "attaches at (um from F)"), size_px=size_px) for v in range(3)]
    if depth_view is not None and box is not None:
        i, j, _ = shade.VIEWS[depth_view]
        k = 3 - i - j
        c = np.asarray(box[0]) / 1000.0
        dcol, dlo, dhi = shade.depth_colors(V, depth_view, c[k] - box[1], c[k] + box[1])
        out.append(shade.render(V, FF, depth_view, title=title.split(",")[0] + ", colour = depth", box=box,
                                vcol=dcol, path=P, labels=labels, markers=mk, size_px=size_px,
                                cbar=("turbo", dlo, dhi, "depth: " + "xyz"[k] + " (µm)")))
    return out


N_STEP25G = 3
MID_HALF_UM = 20.0
ANCHOR_MAX_OFF_NM = 8000.0
ANCHORED = True
ANCHOR_ALL = False
JTOUR = False
JUNC_MARKERS = False
N_JTOUR = 2
JTOUR_ZOOM_UM = 6.0
JTOUR_MATCH_NM = 4000.0
FINE_HALF_UM = 6.0


def mesh_path_mode(root, world, llm, V, mg, F, M, t1, log, FF=None, n=None, cand_only=False, tag="",
                   anchor=None):
    """Cut localisation on the true-connectivity mesh path F->M (see NOTES v8/v9).
    n: samples per step (default N_STEP2G etc.); cand_only: return the candidate dict instead of points."""
    H = _H()
    a, b = mg.nearest(F), mg.nearest(M)
    if a == b:
        log("mesh path: F and M on same vertex")
        return None
    pp = mg.path(a, b)
    if pp is None or len(pp) < 3:
        log("mesh path: no path")
        return None
    P = meshpath.smooth_path(mg.P[pp], 4)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    katt, _ = mg.attach(pp)
    cv = cum[katt] / 1000.0
    L = cum[-1]
    log(f"mesh path F->M {len(pp)} verts {L/1000:.0f}um")
    mk = [(P[0], "F", "magenta"), (P[-1], "M", "saddlebrown")]
    shaded = FF is not None and getattr(mg, "inv", None) is not None
    # step 2: whole segment coloured by attachment position
    step = max(2000.0, L / 30.0)
    lab = _whole_labels(cum, step)
    labels = [(P[k], str(i)) for i, k in enumerate(lab)]
    title = "colour = where it attaches along the F->M path"
    if anchor is not None:
        # v12: anchored chain: start at the path point nearest step 1's merge estimate X, skip the
        # whole-path pick (step 2g) and always run the +-20 um mid zoom (label step 2 um).
        if not shaded:
            return None
        dX = np.linalg.norm(P - np.asarray(anchor, float)[None], axis=1)
        k = int(np.argmin(dX))
        if dX[k] > ANCHOR_MAX_OFF_NM:
            log(f"{tag}anchor {dX[k]/1000:.1f}um off the path, skip")
            return None
        log(f"{tag}anchored at {cum[k]/1000:.1f}um from F ({dX[k]/1000:.1f}um from X)")
        step = 8000.0
        if any(np.linalg.norm(np.asarray(anchor, float) - q) < 1.0 for q in _JUNC) and dX[k] < 3000.0:
            # v13: X is a marked junction (an exact position) on the path: go straight to the fine step
            # (the +-20 um mid zoom tends to drift away from an exact anchor).
            log(f"{tag}anchor is a marked junction: skip the mid zoom")
            step = 0.0
    else:
        if shaded:
            imgs = _att_imgs(V, FF, mg.inv, cv, P, labels, mk, title)
        else:
            imgs = [render.projection(mg.P, v, title=title, path=P, labels=labels, markers=mk, cvals=cv,
                                      clabel="attaches at (um from F)", size_in=10.0) for v in range(3)]
        for i, png in enumerate(imgs):
            H._save(png, f"{tag}att{i}.png")
        txt = P_STEP2G.format(prev=t1[-1500:], n=len(lab), step=f"{step/1000:.1f}")
        ks = [lab[v] for v in _ask_many(llm, txt, imgs, n or N_STEP2G, log, tag + "step2g") if 0 <= v < len(lab)]
        if not ks:
            log("step2g: no answers")
            return None
        k, ds = _median_k(cum, ks)
        log(f"step2g samples at {[round(d/1000, 1) for d in ds]} um -> {cum[k]/1000:.1f} um from F")
    # step 2.5: mid zoom when the whole-path labels are coarse
    if shaded and step > 3000.0:
        half = MID_HALF_UM
        st = max(1000.0, min(2000.0, step / 4))
        lab2 = _labels(P, cum, P[k], half * 1000, st, must=k)
        labels2 = [(P[j], str(i)) for i, j in enumerate(lab2)]
        lo, hi = (cum[k] - 35000) / 1000, (cum[k] + 35000) / 1000
        imgs2 = _att_imgs(V, FF, mg.inv, cv, P, labels2, mk, f"zoom ±{half:g} µm, colour = attachment position",
                          box=(P[k], half), vmin=lo, vmax=hi, depth_view=0)
        for i, png in enumerate(imgs2):
            H._save(png, f"{tag}att_mid{i}.png")
        txt2 = P_STEP25G.format(default=lab2.index(k), half=f"{half:g}", n=len(lab2), step=f"{st/1000:.1f}")
        ks2 = [lab2[v] for v in _ask_many(llm, txt2, imgs2, n or N_STEP25G, log, tag + "step25g") if 0 <= v < len(lab2)]
        if ks2:
            k, ds2 = _median_k(cum, ks2)
            log(f"step25g samples at {[round(d/1000, 1) for d in ds2]} um -> {cum[k]/1000:.1f} um")
    # step 3: fine zoom
    half = FINE_HALF_UM if shaded else 7.0
    fstep = 500.0 if shaded else 600.0
    lab3 = _labels(P, cum, P[k], half * 1000, fstep, must=k)
    labels3 = [(P[j], str(i)) for i, j in enumerate(lab3)]
    lo, hi = (cum[k] - 12000) / 1000, (cum[k] + 12000) / 1000
    if shaded:
        imgs3 = _att_imgs(V, FF, mg.inv, cv, P, labels3, mk, f"zoom ±{half:g} µm, colour = attachment position",
                          box=(P[k], half), vmin=lo, vmax=hi, depth_view=0)
    else:
        imgs3 = [render.projection(mg.P, v, title=f"zoom ±{half:g} µm, colour = attachment position",
                                   box=(P[k], half), path=P, labels=labels3, markers=mk, cvals=cv,
                                   clabel="attaches at (um from F)", vmin=lo, vmax=hi, size_in=9.0,
                                   nmax=200000) for v in range(3)]
        imgs3.append(render.projection(mg.P, 0, title=f"zoom ±{half:g} µm, colour = depth", box=(P[k], half),
                                       path=P, labels=labels3, markers=mk, size_in=9.0, nmax=200000))
    for i, png in enumerate(imgs3):
        H._save(png, f"{tag}att_fine{i}.png")
    default = lab3.index(k)
    txt3 = P_STEP3G.format(default=default, half=f"{half:g}", n=len(lab3), step=f"{fstep/1000:g}")
    ks3 = [lab3[v] for v in _ask_many(llm, txt3, imgs3, n or N_STEP3G, log, tag + "step3g", effort="low") if 0 <= v < len(lab3)]
    if ks3:
        k, ds3 = _median_k(cum, ks3)
        log(f"step3g samples at {[round(d/1000, 1) for d in ds3]} um -> {cum[k]/1000:.1f} um")
    log(f"{tag}cut at {cum[k]/1000:.1f}um from F pos {np.round(P[k]).tolist()}")
    if cand_only:
        return dict(k=k, P=P, cum=cum, katt=katt, L=L, pos=P[k])
    pts = _pair_points(world, root, P, cum, k, log) or [None, None]
    if pts[0] is None or pts[1] is None:
        log("snap failed in mesh path mode")
        return None
    return {"decision_version": "1", "action": "split", "sources_nm_xyz": [pts[0]],
            "sinks_nm_xyz": [pts[1]], "notes": f"mesh path mode cut {cum[k]/1000:.1f}um from F of {L/1000:.0f}"}


# ---------------------------------------------------------------- v10: several hypotheses + split-preview judge
def _hypotheses(samples, med, log, sep_nm=6000.0):
    """Distinct (F, M, X, text) hypotheses: consensus first, then the other samples' best answers, then
    the alternatives (consensus sample's first). Distinct = merge estimates more than sep_nm apart."""
    order = [med] + [i for i in range(len(samples)) if i != med]
    def fmt(p):
        return "(" + ", ".join(f"{v/1000:.0f}" for v in p) + ")"

    def txt(t, F, M, X, alt):
        head = ("Follow up its ALTERNATIVE (second-best) hypothesis" if alt else "Follow up its main hypothesis")
        return (t[-1200:] + f"\n---\n{head}: foreign point F = {fmt(F)} um, main point M = {fmt(M)} um, "
                f"merge estimate {fmt(X)} um.")
    pool = [(samples[i][1], samples[i][2], samples[i][3],
             txt(samples[i][0], samples[i][1], samples[i][2], samples[i][3], False)) for i in order]
    pool += [(a[0], a[1], a[2], txt(samples[i][0], a[0], a[1], a[2], True))
             for i in order for a in [samples[i][4]] if a is not None]
    hyps, support = [], []
    for F, M, X, t in pool:
        d = [np.linalg.norm(X - h[2]) for h in hyps]
        if d and min(d) < sep_nm:
            support[int(np.argmin(d))] += 1
            continue
        hyps.append((F, M, X, t))
        support.append(1)
    log(f"hypotheses: {[(np.round(h[2]/1000).tolist(), s) for h, s in zip(hyps, support)]}")
    return hyps[:N_HYP]


def _side_colors(cv_raw, cut_um):
    """Orange-red for the part cut away (attaches on the F side of the cut), blue for the part that stays."""
    col = np.empty((len(cv_raw), 3))
    away = cv_raw < cut_um
    col[away] = (0.95, 0.42, 0.15)
    col[~away] = (0.25, 0.5, 0.95)
    return col


def _judge(llm, V, FF, mg, cands, log):
    H = _H()
    LET = "ABCDEFGH"
    imgs, desc = [], []
    zoom = 8.0
    if JUDGE_LOCAL:
        zoom = 5.0
    for ci, c in enumerate(cands):
        cv_raw = (c["cum"][c["katt"]] / 1000.0)[mg.inv]
        if JUDGE_LOCAL:
            col = _side_colors(cv_raw, c["cum"][c["k"]] / 1000.0)
            mk = [(c["pos"], f"{LET[ci]}", "black")]
            box = (c["pos"], zoom)
            imgs.append(shade.render(V, FF, 0, title=f"candidate {LET[ci]}: sides", vcol=col, markers=mk, box=box,
                                     size_px=650))
            cz = c["pos"][2] / 1000.0
            dcol, dlo, dhi = shade.depth_colors(V, 0, cz - zoom, cz + zoom)
            imgs.append(shade.render(V, FF, 0, title=f"candidate {LET[ci]}: depth", vcol=dcol, markers=mk, box=box,
                                     size_px=650, cbar=("turbo", dlo, dhi, "depth: z (µm)")))
            imgs.append(shade.render(V, FF, 1, title=f"candidate {LET[ci]}: sides", vcol=col, markers=mk, box=box,
                                     size_px=650))
            p = c["pos"] / 1000
            desc.append(f"{LET[ci]}: cut at ({p[0]:.0f}, {p[1]:.0f}, {p[2]:.0f}) um (images {3*ci+1}-{3*ci+3}).")
            continue
        col = _side_colors(cv_raw, c["cum"][c["k"]] / 1000.0)
        mk = [(c["pos"], f"cut {LET[ci]}", "black")]
        away = float(np.mean(cv_raw < c["cum"][c["k"]] / 1000.0))
        imgs.append(shade.render(V, FF, 0, title=f"candidate {LET[ci]}: whole segment", vcol=col, markers=mk,
                                 size_px=750))
        imgs.append(shade.render(V, FF, 1, title=f"candidate {LET[ci]}: whole segment", vcol=col, markers=mk,
                                 size_px=750))
        imgs.append(shade.render(V, FF, 0, title=f"candidate {LET[ci]}: zoom ±{zoom:g} µm", vcol=col,
                                 markers=mk, box=(c["pos"], zoom), size_px=750))
        p = c["pos"] / 1000
        desc.append(f"{LET[ci]}: cut at ({p[0]:.0f}, {p[1]:.0f}, {p[2]:.0f}) um; the orange part is about "
                    f"{100*away:.0f}% of the segment's surface (images {3*ci+1}-{3*ci+3}).")
    for i, png in enumerate(imgs):
        H._save(png, f"judge{i}.png")
    txt = (P_JUDGE_LOCAL if JUDGE_LOCAL else P_JUDGE).format(zoom=f"{zoom:g}", cands="\n".join(desc))
    content = [{"type": "text", "text": txt}] + [H._img(p) for p in imgs]
    content[-1] = dict(content[-1], cache_control={"type": "ephemeral"})

    def one(_):
        try:
            t = H.ask(llm, content, log, max_tokens=5000, effort="medium")
            j = H._parse_json(t) or {}
            b = str(j.get("best", "")).strip().upper()[:1]
            return LET.index(b) if b and b in LET[:len(cands)] else None
        except Exception:  # noqa: BLE001
            log("judge call failed", traceback.format_exc())
            return None
    votes = [v for v in _samples(one, N_JUDGE) if v is not None]
    log(f"judge votes: {votes}")
    # Keep the primary (consensus) candidate unless every judge sample prefers the same other candidate.
    # (Round-4 probe: switches on split votes never bracketed the cut; the unanimous ones did twice.)
    if len(votes) == N_JUDGE and len(set(votes)) == 1:
        return int(votes[0])
    return 0


def _jtour(llm, V, FF, junc, log):
    """v13 junction tournament: local close-ups of the largest skeleton junctions, Claude scores each
    0-10 for 'false-merge site'. Returns the mean score per junction (None on failure)."""
    H = _H()
    if not junc:
        return None
    imgs = []
    z = JTOUR_ZOOM_UM
    for i, p in enumerate(junc):
        mk = [(p, f"J{i}", "black")]
        for v in (0, 1):
            a, b, _ = shade.VIEWS[v]
            k = 3 - a - b
            c = p[k] / 1000.0
            dcol, dlo, dhi = shade.depth_colors(V, v, c - z, c + z)
            imgs.append(shade.render(V, FF, v, title=f"J{i}", vcol=dcol, markers=mk, box=(p, z), size_px=480,
                                     cbar=("turbo", dlo, dhi, "depth: " + "xyz"[k] + " (µm)")))
    for i, png in enumerate(imgs):
        H._save(png, f"jtour{i}.png")
    txt = P_JTOUR.format(zoom=f"{z:g}", n=len(junc), last=len(junc) - 1)
    content = [{"type": "text", "text": txt}]
    for i in range(len(junc)):
        content.append({"type": "text", "text": f"J{i}:"})
        content += [H._img(imgs[2 * i]), H._img(imgs[2 * i + 1])]
    content[-1] = dict(content[-1], cache_control={"type": "ephemeral"})

    def one(_):
        try:
            t = H.ask(llm, content, log, max_tokens=4000, effort="medium")
            j = (H._parse_json(t) or {}).get("scores", {})
            out = np.full(len(junc), np.nan)
            for key, val in j.items():
                try:
                    out[int(str(key).strip().upper().lstrip("J"))] = float(val)
                except Exception:  # noqa: BLE001
                    pass
            return out
        except Exception:  # noqa: BLE001
            log("jtour call failed", traceback.format_exc())
            return None
    res = [r for r in _samples(one, N_JTOUR) if r is not None]
    if not res:
        return None
    sc = np.nanmean(np.array(res), axis=0)
    log(f"jtour scores: {np.round(sc, 1).tolist()}")
    return sc


def multi_hypothesis(root, world, llm, V, mg, samples, med, log, FF, junc=None):
    hyps = _hypotheses(samples, med, log)
    tag = lambda i: f"h{i}_"  # noqa: E731

    # v12: the primary hypothesis is also localised by an anchored chain that starts at its merge
    # estimate X (step 1's X is often within ~5 um of the cut while the whole-path pick wanders off).
    jobs = [(0, False)] + ([(0, True)] if ANCHORED else []) + [(i, False) for i in range(1, len(hyps))]
    # v13: anchored chains for the alternative hypotheses too (their merge estimate is often a marked
    # junction now, i.e. an exact position)
    if ANCHORED and ANCHOR_ALL:
        jobs += [(i, True) for i in range(1, len(hyps))]

    def loc(job):
        i, anch = job
        F, M, X, t = hyps[i]
        try:
            # primary hypothesis: h003's localisation (3 samples per step, median); alternatives: 1 sample
            return mesh_path_mode(root, world, llm, V, mg, F, M, t, log, FF=FF, n=None if i == 0 else 1,
                                  cand_only=True, tag=tag(i) + ("a_" if anch else ""),
                                  anchor=X if anch else None)
        except Exception:  # noqa: BLE001
            log(f"hypothesis {i} failed", traceback.format_exc())
            return None
    with ThreadPoolExecutor(len(jobs) + 1) as ex:
        fut_j = ex.submit(_jtour, llm, V, FF, junc, log) if (JTOUR and junc) else None
        res = list(ex.map(loc, jobs))
        try:
            jsc = fut_j.result() if fut_j is not None else None
        except Exception:  # noqa: BLE001
            log("jtour failed", traceback.format_exc())
            jsc = None
    names = [f"{i}{'a' if a else ''}" for i, a in jobs]
    cands = []
    for i, c in enumerate(res):
        if c is None:
            continue
        d = [np.linalg.norm(c["pos"] - o["pos"]) for o in cands]
        if d and min(d) < 3000.0:
            cands[int(np.argmin(d))]["support"] += 1
            continue
        c["support"] = 1
        c["hyp"] = names[i]
        cands.append(c)
    log(f"{len(cands)} distinct candidate cuts: {[(np.round(c['pos']/1000).tolist(), c['support']) for c in cands]}")
    if not cands:
        return None
    # v13: the junction the tournament scores highest (if clearly suspicious) is one more vote for the
    # chain candidate that lies at it.
    if jsc is not None and np.any(np.isfinite(jsc)):
        jb = int(np.nanargmax(jsc))
        if jsc[jb] >= 5:
            d = [np.linalg.norm(c["pos"] - junc[jb]) for c in cands]
            ci = int(np.argmin(d))
            if d[ci] < JTOUR_MATCH_NM:
                cands[ci]["support"] += 1
                log(f"jtour: J{jb} (score {jsc[jb]:.1f}) matches candidate {ci} ({d[ci]/1000:.1f}um): support +1")
            else:
                log(f"jtour: J{jb} (score {jsc[jb]:.1f}) is {min(d)/1000:.1f}um from every candidate")
    # v12: agreement between independent localisation chains is evidence. The best-supported
    # candidate becomes the primary (ties keep the old order: consensus hypothesis first), and the judge
    # may only switch to a candidate with the same support; a unique top support of >= 2 skips the judge.
    cands = sorted(cands, key=lambda c: -c["support"])
    sup = [c["support"] for c in cands]
    if len(cands) == 1 or (sup[0] >= 2 and sup[1] < sup[0]):
        b = 0
    else:
        b = _judge(llm, V, FF, mg, cands, log)
        if sup[b] < sup[0]:
            log(f"judge pick {b} has lower support ({sup[b]} < {sup[0]}): keep the primary")
            b = 0
    c = cands[b]
    P, cum, k = c["P"], c["cum"], c["k"]
    log(f"chosen candidate {b} (hypothesis {c['hyp']}) at {np.round(c['pos']).tolist()}")
    pts = _pair_points(world, root, P, cum, k, log) or [None, None]
    if pts[0] is None or pts[1] is None:
        log("snap failed in multi-hypothesis mode")
        return None
    return {"decision_version": "1", "action": "split", "sources_nm_xyz": [pts[0]], "sinks_nm_xyz": [pts[1]],
            "notes": f"multi-hypothesis: candidate {b} of {len(cands)} (hyp {c['hyp']}), cut {cum[k]/1000:.1f}um "
                     f"from F of {c['L']/1000:.0f}"}
