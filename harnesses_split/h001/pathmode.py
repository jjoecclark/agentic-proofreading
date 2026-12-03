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
from prompts import P_STEP1, P_STEP2, P_STEP3

OFFSET_NM = 2000.0
N_STEP2 = 3
N_STEP1 = 3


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


def step1(llm, V, jt, somas, log):
    """Returns list of (text, F, M, X) samples (valid ones only)."""
    H = _H()
    markers = [(p, f"thick r={r/1000:.1f}", "blue") for p, r in somas[:3]]
    ov = [render.projection(V, k, title="whole segment", markers=markers) for k in range(3)]
    for k, png in enumerate(ov):
        H._save(png, f"ov{k}.png")
    stats = (f"Skeleton cable length ~{jt.total/1000:.0f} um; bounding box "
             f"{np.round(V.min(0)/1000).astype(int).tolist()} to "
             f"{np.round(V.max(0)/1000).astype(int).tolist()} um. "
             "Blue squares mark the thickest places (possible somata): "
             + (", ".join(f"({p[0]/1000:.0f},{p[1]/1000:.0f},{p[2]/1000:.0f}) r={r/1000:.1f}um"
                          for p, r in somas[:3]) or "none found") + ".")
    c1 = [{"type": "text", "text": P_STEP1.format(stats=stats)}] + [H._img(p) for p in ov]

    def one(_):
        try:
            t = H.ask(llm, c1, log, max_tokens=6000, effort="medium")
        except Exception:  # noqa: BLE001
            log("step1 call failed", traceback.format_exc())
            return None
        j = H._parse_json(t) or {}
        F, M, X = _xyz(j.get("foreign_point", [])), _xyz(j.get("main_point", [])), _xyz(j.get("merge_point", []))
        if F is None or M is None:
            return None
        return t, F, M, (X if X is not None else (F + M) / 2)

    with ThreadPoolExecutor(N_STEP1) as ex:
        res = [r for r in ex.map(one, range(N_STEP1)) if r is not None]
    return res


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
    for _, F_, M_, X_ in samples:
        try:
            pp = nx.shortest_path(skel.G, geo.nearest_node(skel, F_), geo.nearest_node(skel, M_), weight="w")
            off.append(float(np.min(np.linalg.norm(skel.nodes_nm[pp] - X_[None], axis=1))))
        except Exception:  # noqa: BLE001
            off.append(1e9)
    log(f"step-1 merge estimates off own path: {[round(o / 1000, 1) for o in off]} um")
    ok = [i for i, o in enumerate(off) if o < 8000] or list(range(len(samples)))
    Xs = np.array([samples[i][3] for i in ok])
    med = ok[int(np.argmin([np.linalg.norm(Xs - x[None], axis=1).sum() for x in Xs]))]
    t1, F, M, X = samples[med]
    log(f"consensus sample {med}: F={np.round(F/1000).tolist()} M={np.round(M/1000).tolist()} "
        f"X={np.round(X/1000).tolist()}; X spread "
        f"{[round(float(np.linalg.norm(x - X))/1000, 1) for x in Xs]} um")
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
    pts = []
    for delta in (-OFFSET_NM, OFFSET_NM):
        r = place.snap(world, root, _point_at(P, cum, k, delta), log=log)
        pts.append(None if r is None else [float(x) for x in r[0]])
    if pts[0] is None or pts[1] is None:
        log("snap failed in path mode")
        return None
    return {"decision_version": "1", "action": "split", "sources_nm_xyz": [pts[0]],
            "sinks_nm_xyz": [pts[1]], "notes": f"path mode cut {cum[k]/1000:.1f}um from F"}
