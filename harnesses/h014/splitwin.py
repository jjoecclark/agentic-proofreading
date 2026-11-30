"""Split locator + detector (round 8): Claude inspects the window around the candidate cut.

Measured on train with wide-spaced partition probes (sources/sinks 15 um, 30 um and far along the
path on each side): the true cut lies within ~±15 um (path distance) of
  * the most balanced L2 bridge on the soma-soma path, in 4/11 two-soma split tasks;
  * the globally most balanced L2 bridge, in 17/37 other split tasks.
So the bridge tells *where to look*; this module asks Claude (a) whether two different cells are
joined inside that ~30 um window and (b) at which numbered point along the fine mesh path.
"""
import json
import re

import networkx as nx
import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

import splitllm as S

MODEL = "claude-opus-5-5"
REACH = 15000.0       # path distance of the window ends from the bridge
WIN_HALF = 20000.0    # half size of the zoom box
LABEL_STEP = 2500.0   # spacing of the numbered candidate points along the fine path
PAIR_HALF = 2000.0    # source/sink at +-this along the fine path around the chosen point
ZOOM = False          # (tried: free close-up pick of a 1-um label; no better)
GRID = True          # round 10: candidate-grid locator (splitgrid.py)
GRID_SAMPLES = 10    # round 11: votes are consistent across samples; 10 keeps the vote ratio stable
GRID_SNAP = 3000.0    # round 11: vote-interpolated grid pick within this (arc) of the bridge -> bridge point
GRID_LMC = 3000.0     # round 11: else refine the pick by the local mesh min-cut within +-3 um
MC2 = True            # round 9: bridge vs mesh min-cut, Claude picks (see locate)
MC_SAMPLES = 4
MC = False             # final step: Claude picks among distinct candidate cuts (its own, bridge, min-cut)
MC_MERGE = 2000.0     # candidates closer than this are one
CAND_BOX = 12000.0
CUT_BALL = 1000.0
MC_EM = True          # add EM sections to each candidate
FAR_PAIR = 6500.0      # round 13: L2 pair farther apart than this -> chunk-face placement
FACE_OFF = 1200.0
SCAN_L2PAIR = True    # round 12: L2-node pair placement at the scan pick (overrides the snap below)
SCAN_SNAP = 3500.0    # round 12: scan pick within this of the global bridge -> bridge point
SCAN = True           # round 12: locator = bridgedet scan along the window (non-soma)
BRIDGE_DET = True     # round 12: combine the window score with bridgedet's score (mean of the two)
BD_SAMPLES = 5    # round 14: was 3
BD_MIN_WIN = 50.0     # window score below this cannot reach the gate: skip the bridge detector
ZOOM_MIN_CONF = 70.5   # round 12: gate on mean(window, bridge) (was 72.5 on the window score alone)   # round 9: run the cut-choice step only when the split will be emitted (= harness.SPLIT_CONF)
ZOOM_REACH = 6000.0
ZOOM_STEP = 1000.0
ZOOM_BOX = 8000.0
import os as _os
DEV_MODE = ""
POINT_MODE = _os.environ.get("SPLIT_POINT_MODE", "llm")    # "bridge" = DEV: no LLM, point nearest the bridge

SYSTEM = open(__import__("os").path.join(__import__("os").path.dirname(__file__),
                                         "prompt_splitwin.txt")).read()


# ------------------------------------------------------------------------------- candidate bridge
def bridge_sizes(H, r):
    """{(parent, child): size of child's side} for every bridge of connected graph H (DFS tree at r)."""
    br = list(nx.bridges(H))
    T = nx.dfs_tree(H, r)
    sz = {}
    for x in nx.dfs_postorder_nodes(T, r):
        sz[x] = 1 + sum(sz[c] for c in T.successors(x))
    out = {}
    for u, v in br:
        if T.has_edge(u, v):
            out[(u, v)] = sz[v]
        elif T.has_edge(v, u):
            out[(v, u)] = sz[u]
    return out


def global_balanced(G):
    H = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    n = H.number_of_nodes()
    bs = bridge_sizes(H, next(iter(H.nodes)))
    if not bs:
        return None
    (u, v), s = max(bs.items(), key=lambda kv: min(kv[1], n - kv[1]))
    return u, v, min(s, n - s), n


def side_walk(G, u, v, reach=REACH):
    """Node on u's side (edge u-v removed) at path distance ~reach from u, toward u-side's far end;
    returns (node, path from u to it) and the side's node set."""
    H = G.copy()
    H.remove_edge(u, v)
    comp = nx.node_connected_component(H, u)
    sub = H.subgraph(comp)
    dd = nx.single_source_dijkstra_path_length(sub, u, weight="w")
    far = max(dd, key=dd.get)
    p = nx.shortest_path(sub, u, far, weight="w")
    k = min(range(len(p)), key=lambda i: abs(dd[p[i]] - reach))
    return p[: k + 1], comp


# ------------------------------------------------------------------------------------ fine path
def local_mesh_path(v, f, pa, pb, lo, hi, bridge_nm=300.0):
    keep = np.all((v >= lo) & (v <= hi), axis=1)
    idx = np.nonzero(keep)[0]
    if len(idx) < 10:
        return None
    remap = -np.ones(len(v), np.int64)
    remap[idx] = np.arange(len(idx))
    ff = remap[f]
    ff = ff[np.all(ff >= 0, axis=1)]
    u = v[idx]
    e = np.concatenate([ff[:, [0, 1]], ff[:, [1, 2]], ff[:, [2, 0]]])
    n = len(u)
    M = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    k, lab = connected_components(M, directed=False)
    if k > 1:
        pr = cKDTree(u).query_pairs(bridge_nm, output_type="ndarray")
        if len(pr):
            pr = pr[lab[pr[:, 0]] != lab[pr[:, 1]]]
            e = np.concatenate([e, pr])
    w = np.linalg.norm(u[e[:, 0]] - u[e[:, 1]], axis=1) + 1.0
    W = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    W = W.maximum(W.T)
    tr = cKDTree(u)
    a, b = int(tr.query(pa)[1]), int(tr.query(pb)[1])
    d, pred = dijkstra(W, directed=False, indices=a, return_predecessors=True)
    if not np.isfinite(d[b]):
        return None
    p = [b]
    while p[-1] != a:
        p.append(int(pred[p[-1]]))
        if p[-1] < 0:
            return None
    return u[np.array(p[::-1])]


def local_graph(v, f, lo, hi, bridge_nm=300.0):
    keep = np.all((v >= lo) & (v <= hi), axis=1)
    idx = np.nonzero(keep)[0]
    remap = -np.ones(len(v), np.int64)
    remap[idx] = np.arange(len(idx))
    ff = remap[f]
    ff = ff[np.all(ff >= 0, axis=1)]
    u = v[idx]
    e = np.concatenate([ff[:, [0, 1]], ff[:, [1, 2]], ff[:, [2, 0]]])
    n = len(u)
    M = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    k, lab = connected_components(M, directed=False)
    if k > 1:
        pr = cKDTree(u).query_pairs(bridge_nm, output_type="ndarray")
        if len(pr):
            pr = pr[lab[pr[:, 0]] != lab[pr[:, 1]]]
            e = np.concatenate([e, pr])
    e = e[e[:, 0] != e[:, 1]]
    return u, e, ff


def mesh_mincut(v, f, ma, mb, lo, hi, r_end=1500.0):
    """Shortest surface loop separating the two window ends: min s-t cut on the local mesh graph with
    capacity = edge length (nm). Returns the centre of the cut edges, or None."""
    from scipy.sparse.csgraph import maximum_flow
    u, e, _ = local_graph(v, f, lo, hi)
    n = len(u)
    if n < 50:
        return None
    w = np.maximum(1, np.round(np.linalg.norm(u[e[:, 0]] - u[e[:, 1]], axis=1))).astype(np.int32)
    S_, T_ = n, n + 1
    ds, dt = np.linalg.norm(u - ma, axis=1), np.linalg.norm(u - mb, axis=1)
    src = np.nonzero(ds < r_end)[0]
    snk = np.nonzero(dt < r_end)[0]
    if len(src) == 0 or len(snk) == 0:
        return None
    BIG = np.int32(10 ** 8)
    rows = np.concatenate([e[:, 0], e[:, 1], np.full(len(src), S_), snk])
    cols = np.concatenate([e[:, 1], e[:, 0], src, np.full(len(snk), T_)])
    cap = np.concatenate([w, w, np.full(len(src), BIG, np.int32), np.full(len(snk), BIG, np.int32)])
    C = coo_matrix((cap, (rows, cols)), shape=(n + 2, n + 2)).tocsr()
    C.sum_duplicates()
    res = maximum_flow(C, S_, T_)
    if res.flow_value <= 0 or res.flow_value >= BIG:
        return None
    # residual reachability from S
    F = res.flow
    R = (C - F).tocsr()
    R.data[R.data < 0] = 0
    R.eliminate_zeros()
    from scipy.sparse.csgraph import breadth_first_order
    reach = breadth_first_order(R, S_, directed=True, return_predecessors=False)
    side = np.zeros(n + 2, bool)
    side[reach] = True
    cut = e[side[e[:, 0]] != side[e[:, 1]]]
    if len(cut) == 0:
        return None
    mid = (u[cut[:, 0]] + u[cut[:, 1]]) / 2
    return mid.mean(0), float(res.flow_value)


def refined_bridge(v, f, fine, arc, sb, reach=5000.0, pad=4000.0):
    ea, eb = at(fine, arc, sb - reach), at(fine, arc, sb + reach)
    mid = at(fine, arc, sb)
    lo = np.minimum(np.minimum(ea, eb), mid) - pad
    hi = np.maximum(np.maximum(ea, eb), mid) + pad
    mc = mesh_mincut(v, f, ea, eb, lo, hi, r_end=1000.0)
    return None if mc is None else mc[0]


def resample(Pts, step):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pts, axis=0), axis=1))]
    out = []
    s = 0.0
    while s <= arc[-1] + 1e-6:
        out.append(at(Pts, arc, s))
        s += step
    return np.array(out), arc


def at(Pts, arc, s):
    s = float(np.clip(s, 0, arc[-1]))
    k = int(np.clip(np.searchsorted(arc, s) - 1, 0, len(arc) - 2))
    t = (s - arc[k]) / max(arc[k + 1] - arc[k], 1e-9)
    return Pts[k] + t * (Pts[k + 1] - Pts[k])


# ------------------------------------------------------------------------------------- rendering
def render(v, f, pos, sideU, c, path_pts, labels_pts, box_lo, box_hi):
    lo, hi = v.min(0), v.max(0)
    pts, nrm, _ = S.surface_samples(v, f, lo, hi, step_nm=max((hi - lo).max() / 1300, 100))
    tr = cKDTree(pos)
    isU = np.isin(tr.query(pts)[1], np.fromiter(sideU, int))
    col = np.where(isU[:, None], [[225, 35, 35]], [[35, 85, 225]])
    ov = [S.shaded_image(pts, nrm, ax, lo, hi, size=560, base=col, marks=[(c, "", (0, 170, 0))])
          for ax in ((0, 1), (0, 2))]
    # draw the window box on the overview
    for im, ax in zip(ov, ((0, 1), (0, 2))):
        i, j = ax
        span = max(hi[i] - lo[i], hi[j] - lo[j]) * 1.04
        ci, cj = (lo[i] + hi[i]) / 2, (lo[j] + hi[j]) / 2
        s = 560 / span
        x0, x1 = (box_lo[i] - ci) * s + 280, (box_hi[i] - ci) * s + 280
        y0, y1 = (box_lo[j] - cj) * s + 280, (box_hi[j] - cj) * s + 280
        ImageDraw.Draw(im).rectangle([x0, y0, x1, y1], outline=(0, 160, 0), width=2)
    zp, zn, _ = S.surface_samples(v, f, box_lo, box_hi, step_nm=40)
    zU = np.isin(tr.query(zp)[1], np.fromiter(sideU, int)) if len(zp) else np.zeros(0, bool)
    zc = np.where(zU[:, None], [[225, 35, 35]], [[35, 85, 225]])
    labs = [(p, str(i + 1), (0, 120, 0)) for i, p in enumerate(labels_pts)]
    zm = [S.shaded_image(zp, zn, ax, box_lo, box_hi, size=640, base=zc, labels=labs)
          for ax in ((0, 1), (0, 2), (1, 2))]
    A = Image.new("RGB", (1120, 560), "white")
    A.paste(ov[0], (0, 0))
    A.paste(ov[1], (560, 0))
    B = Image.new("RGB", (1280, 640), "white")
    B.paste(zm[0], (0, 0))
    B.paste(zm[1], (640, 0))
    C = zm[2]
    return A, B, C


def ask(llm, ims, nlab, log, n_samples=2, effort="medium"):
    content = [{"type": "text", "text": "Image 1: whole segment (left x-y, right x-z), window outlined in green."},
               S.img_block(S.png(ims[0])),
               {"type": "text", "text": "Image 2: the 40 um window (left x-y, right x-z) with numbered points "
                                        f"1-{nlab} along the path from the red side to the blue side."},
               S.img_block(S.png(ims[1])),
               {"type": "text", "text": "Image 3: the same window, y-z view."},
               S.img_block(S.png(ims[2])),
               {"type": "text", "text": "Answer as instructed: brief reasoning, then the JSON line."}]
    out = []
    for _ in range(n_samples):
        try:
            msg = llm.messages.create(
                model=MODEL, max_tokens=3000, output_config={"effort": effort},
                system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": content}])
            txt = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            u = msg.usage
            log(f"splitwin llm: {txt.strip()[-600:]} | in={u.input_tokens} cr={u.cache_read_input_tokens} "
                f"out={u.output_tokens}")
            m = re.findall(r"\{[^{}]*\}", txt)
            if m:
                j = json.loads(m[-1])
                out.append((float(j.get("merge", 0)), int(j.get("point", 0) or 0)))
        except Exception as e:  # noqa: BLE001
            log(f"splitwin llm error {e!r}"[:300])
    return out


def locate(world, llm, root, v, f, G, pos, uv, log, n_samples=2, force_grid=False, dev_s=None):
    """uv = (u, v) candidate bridge (L2 node indices). Returns (decision dict or None, info)."""
    import geom
    u, w_ = uv
    info = {}
    pu, sideU = side_walk(G, u, w_)
    pv, _ = side_walk(G, w_, u)
    a, b = pos[pu[-1]], pos[pv[-1]]
    c = (pos[u] + pos[w_]) / 2
    tv = cKDTree(v)
    ma, mb = v[tv.query(a)[1]], v[tv.query(b)[1]]
    lo = np.minimum(np.minimum(ma, mb), c - WIN_HALF) - 3000
    hi = np.maximum(np.maximum(ma, mb), c + WIN_HALF) + 3000
    fine = local_mesh_path(v, f, ma, mb, lo, hi)
    if fine is None:
        # fall back to the L2 path, interpolated
        lp = list(reversed(pu)) + list(pv)
        fine = pos[lp]
        info["fine"] = "l2"
    else:
        info["fine"] = "mesh"
    labels, arc = resample(fine, LABEL_STEP)
    if POINT_MODE == "half_probe":   # DEV: is the cut in the small-side half of the window?
        nU = len(sideU)
        nT = len(nx.node_connected_component(G, u))
        sb_ = arc[int(np.argmin(np.linalg.norm(fine - c, axis=1)))]
        pB = at(fine, arc, sb_)
        U_small = nU < nT - nU
        endU, endV = fine[0], fine[-1]
        large_end, small_end = (endV, endU) if U_small else (endU, endV)
        sn = [geom.snap_to_segment(world, root, v[tv.query(q)[1]]) for q in (large_end, pB, small_end)]
        if any(x is None for x in sn):
            return None, info
        return {"decision_version": "1", "action": "split",
                "sources_nm_xyz": [[float(x) for x in sn[0]], [float(x) for x in sn[1]]],
                "sinks_nm_xyz": [[float(x) for x in sn[2]]]}, info
    labels = labels[1:-1] if len(labels) > 3 else labels
    info["nlab"] = len(labels)
    box_lo, box_hi = c - WIN_HALF, c + WIN_HALF
    if POINT_MODE == "bridge":   # DEV: no LLM, the label nearest the bridge edge midpoint
        res = [(100.0, int(np.argmin(np.linalg.norm(labels - c, axis=1))) + 1)]
    elif POINT_MODE == "bridge_mincut":   # DEV: no LLM, mesh min-cut within +-5 um of the bridge
        sb_ = arc[int(np.argmin(np.linalg.norm(fine - c, axis=1)))]
        q = refined_bridge(v, f, fine, arc, sb_)
        info["bmc"] = None if q is None else [round(x) for x in q]
        q = at(fine, arc, sb_) if q is None else q
        res = [(100.0, 1)]
        s_over = arc[int(np.argmin(np.linalg.norm(fine - q, axis=1)))]
    elif POINT_MODE == "svcut":   # DEV: no LLM, membrane-weighted supervoxel min-cut
        import svcut
        boxes, mine, _ = svcut.collect(world, root, fine)
        g = svcut.build_graph(boxes, mine)
        r = None if g is None else svcut.mincut(*g, fine[0], fine[-1])
        q = c if (r is None or r["center"] is None) else r["center"]
        info["svcut"] = None if r is None else [round(r["flow"], 1), r["nvox"], round(r["mean_I"] or 0)]
        res = [(100.0, 1)]
        s_over = arc[int(np.argmin(np.linalg.norm(fine - q, axis=1)))]
    elif POINT_MODE == "mincut":   # DEV: no LLM, the mesh min-cut
        mc = mesh_mincut(v, f, ma, mb, lo, hi)
        info["mincut"] = None if mc is None else [[round(x) for x in mc[0]], round(mc[1])]
        q = c if mc is None else mc[0]
        res = [(100.0, int(np.argmin(np.linalg.norm(labels - q, axis=1))) + 1)]
        s_over = arc[int(np.argmin(np.linalg.norm(fine - q, axis=1)))]
    elif dev_s is not None:
        res = [(100.0, 1)]
    elif force_grid:   # round 10: two-soma segments, no stage-1 gate (h007 rule fires anyway)
        res = [(100.0, int(np.argmin(np.linalg.norm(labels - c, axis=1))) + 1)]
    else:
        ims = render(v, f, pos, sideU, c, fine, labels, box_lo, box_hi)
        res = ask(llm, ims, len(labels), log, n_samples=n_samples)
    info["llm"] = res
    if not res:
        return None, info
    conf = float(np.mean([r[0] for r in res]))
    pts = [r[1] for r in res if 1 <= r[1] <= len(labels)]
    info["conf"] = conf
    if BRIDGE_DET and POINT_MODE == "llm" and not force_grid and dev_s is None:
        # round 12: second detector on the bridge itself (bridgedet.py); gate on the mean of both
        info["conf_win"] = round(conf, 2)
        bd = None
        if conf >= BD_MIN_WIN:
            try:
                import bridgedet
                bd, bds = bridgedet.score(llm, v, f, G, pos, u, w_, log, n_samples=BD_SAMPLES)
                info["bd"] = bds
            except Exception as e:  # noqa: BLE001
                log(f"bridgedet error {e!r}"[:300])
        conf = (conf + bd) / 2 if bd is not None else conf - 100.0
        info["conf"] = conf
    if pts:
        k = int(round(float(np.median(pts)))) - 1
    else:   # no point named: the label nearest the bridge
        k = int(np.argmin(np.linalg.norm(labels - c, axis=1)))
        info["k_from"] = "bridge"
    p = labels[k]
    # arc position of the chosen label along the fine path
    s0 = arc[int(np.argmin(np.linalg.norm(fine - p, axis=1)))]
    if POINT_MODE in ("mincut", "bridge_mincut", "svcut"):
        s0 = s_over
        p = at(fine, arc, s0)
    info["point1"] = [round(x) for x in p]
    if dev_s is not None:
        s0 = dev_s
        if DEV_MODE.startswith("lmc"):
            rr = float(DEV_MODE[3:] or 3000)
            q = refined_bridge(v, f, fine, arc, s0, reach=rr, pad=3000.0)
            info["lmc"] = None if q is None else [round(x) for x in q]
            if q is not None:
                s0 = float(arc[int(np.argmin(np.linalg.norm(fine - q, axis=1)))])
        p = at(fine, arc, s0)
        info["dev_s"] = dev_s
        info["win_len"] = round(float(arc[-1]))
        conf = -1.0
    if SCAN and POINT_MODE == "llm" and conf >= ZOOM_MIN_CONF and not force_grid:
        # round 12: bridgedet scan over the candidate bridges of the window (replaces the grid here)
        s0 = arc[int(np.argmin(np.linalg.norm(fine - c, axis=1)))]
        info["mc_pick"] = "bridge(default)"
        try:
            import bridgedet
            q, sinfo = bridgedet.scan_pick(llm, v, f, G, pos, list(reversed(pu)) + list(pv), u, w_, log)
            info.update(sinfo)
            if q is not None and SCAN_L2PAIR and "scan_ab" in sinfo:
                # round 12: source/sink = L2 node before the picked edge and the edge's far node
                # (free probes on 14 fired train splits: 5 hits vs 2 for +-2 um on the fine path)
                pa_, pb_ = pos[sinfo["scan_ab"][0]], pos[sinfo["scan_ab"][1]]
                sa = geom.snap_to_segment(world, root, v[tv.query(pa_)[1]])
                sb = geom.snap_to_segment(world, root, v[tv.query(pb_)[1]])
                info["mc_pick"] = "scan_l2pair"
                info["point"] = [round(x) for x in (pa_ + pb_) / 2]
                if (sa is not None and sb is not None and np.linalg.norm(sa - sb) > FAR_PAIR
                        and "scan_e" in sinfo):
                    # round 13: far-apart L2 pair -> its midpoint is a poor cut estimate; straddle the
                    # picked edge's chunk-face interface at +-FACE_OFF nm instead
                    try:
                        import l2face
                        orig, csz = l2face.grid(world)
                        ea, eb = sinfo["scan_e"]
                        I = l2face.interface(v, pos[ea], pos[eb], orig, csz)
                        if I is not None:
                            fa = geom.snap_to_segment(world, root, I[0] - FACE_OFF * I[1], half=(400, 400, 120))
                            fb = geom.snap_to_segment(world, root, I[0] + FACE_OFF * I[1], half=(400, 400, 120))
                            if fa is not None and fb is not None and np.linalg.norm(fa - fb) > 300:
                                info["mc_pick"] = "scan_face"
                                info["face"] = [round(x) for x in I[0]]
                                sa, sb = fa, fb
                    except Exception as e:  # noqa: BLE001
                        log(f"face error {e!r}"[:200])
                if sa is not None and sb is not None and np.linalg.norm(sa - sb) > 300:
                    return {"decision_version": "1", "action": "split",
                            "sources_nm_xyz": [[float(x) for x in sa]],
                            "sinks_nm_xyz": [[float(x) for x in sb]]}, info
                s0 = float(arc[int(np.argmin(np.linalg.norm(fine - q, axis=1)))])
                info["mc_pick"] = "scan(l2pair failed)"
            elif q is not None and np.linalg.norm(q - c) <= SCAN_SNAP:
                info["mc_pick"] = "scan->bridge"   # the bridge point is the precise one when near
            elif q is not None:
                s0 = float(arc[int(np.argmin(np.linalg.norm(fine - q, axis=1)))])
                info["mc_pick"] = "scan"
        except Exception as e:  # noqa: BLE001
            log(f"scan error {e!r}"[:300])
        p = at(fine, arc, s0)
    elif GRID and POINT_MODE == "llm" and (conf >= ZOOM_MIN_CONF or force_grid):
        # round 10: candidate-grid locator (splitgrid.py); default = the bridge point
        import splitgrid
        s0 = arc[int(np.argmin(np.linalg.norm(fine - c, axis=1)))]
        info["mc_pick"] = "bridge(default)"
        try:
            sg, ginfo = splitgrid.pick(llm, v, f, fine, arc, ma, mb, lo, hi, log, n_samples=GRID_SAMPLES)
            info.update(ginfo)
            if sg is not None:
                if abs(sg - s0) <= GRID_SNAP:   # near the bridge: the bridge edge is the precise point
                    info["mc_pick"] = "grid->bridge"
                else:
                    s0 = sg
                    info["mc_pick"] = "grid"
                    if GRID_LMC:   # round 11: local mesh min-cut within +-GRID_LMC of the pick
                        try:
                            q = refined_bridge(v, f, fine, arc, sg, reach=GRID_LMC, pad=3000.0)
                        except Exception as e:  # noqa: BLE001
                            log(f"lmc error {e!r}"[:200])
                            q = None
                        if q is not None:
                            s0 = float(arc[int(np.argmin(np.linalg.norm(fine - q, axis=1)))])
                            info["mc_pick"] = "grid+lmc"
                            info["lmc_s"] = round(s0)
        except Exception as e:  # noqa: BLE001
            log(f"grid error {e!r}"[:300])
        p = at(fine, arc, s0)
    elif MC2 and POINT_MODE == "llm" and conf >= ZOOM_MIN_CONF:
        # round 9: candidates are the bridge and the window mesh min-cut only (free locators;
        # on the window-correct train splits bridge 4/17 and min-cut 2/17 hits, disjoint); Claude's own
        # point is not a candidate (it mostly echoed the window centre). Default: bridge.
        sb_ = arc[int(np.argmin(np.linalg.norm(fine - c, axis=1)))]
        s0 = sb_
        info["mc_pick"] = "bridge(default)"
        try:
            mc = mesh_mincut(v, f, ma, mb, lo, hi)
        except Exception as e:  # noqa: BLE001
            log(f"mincut error {e!r}"[:200])
            mc = None
        if mc is not None:
            sm_ = arc[int(np.argmin(np.linalg.norm(fine - mc[0], axis=1)))]
            info["mc_cands"] = [round(sb_), round(sm_)]
            if np.linalg.norm(at(fine, arc, sm_) - at(fine, arc, sb_)) > MC_MERGE:
                distinct = [("bridge", sb_), ("mincut", sm_)]
                try:
                    lu, le, lf = local_graph(v, f, lo, hi)
                    labs_ = []
                    for nm, sv in distinct:
                        lb = cut_sides(lu, le, ma, mb, at(fine, arc, sv))
                        labs_.append(lb if lb is not None else arc_sides(lu, fine, arc, sv))
                    ims2 = [render_cand(lu, lf, lb, at(fine, arc, d[1])) for d, lb in zip(distinct, labs_)]
                    ems = []
                    for d, lb in zip(distinct, labs_):
                        try:
                            ems.append(render_em_cand(world, root, lu, lb, at(fine, arc, d[1])))
                        except Exception as e:  # noqa: BLE001
                            log(f"em render error {e!r}"[:200])
                            ems.append(None)
                    votes = []
                    for k in range(MC_SAMPLES):
                        order = [0, 1] if k % 2 == 0 else [1, 0]
                        ch = ask_mc(llm, ims, [ims2[i] for i in order], log, n_samples=1,
                                    ems=[ems[i] for i in order])
                        votes += [order[x - 1] for x in ch if 1 <= x <= 2]
                except Exception as e:  # noqa: BLE001
                    log(f"mc error {e!r}"[:300])
                    votes = []
                info["mc_votes"] = votes
                if votes and votes.count(1) * 2 > len(votes):
                    s0 = sm_
                    info["mc_pick"] = "mincut"
                elif votes:
                    info["mc_pick"] = "bridge"
        p = at(fine, arc, s0)
    qa, qb = at(fine, arc, s0 - PAIR_HALF), at(fine, arc, s0 + PAIR_HALF)
    sa = geom.snap_to_segment(world, root, v[tv.query(qa)[1]])
    sb = geom.snap_to_segment(world, root, v[tv.query(qb)[1]])
    info["point"] = [round(x) for x in p]
    if sa is None or sb is None:
        return None, info
    return {"decision_version": "1", "action": "split",
            "sources_nm_xyz": [[float(x) for x in sa]], "sinks_nm_xyz": [[float(x) for x in sb]]}, info


def arc_sides(u, fine, arc, s, gap=300.0):
    """Fallback side labels when a 1-um ball does not disconnect the window ends: by arc position of
    the nearest fine-path point (1 = before s, 2 = after s)."""
    k = cKDTree(fine).query(u)[1]
    a = arc[k]
    out = np.zeros(len(u), np.int8)
    out[a < s - gap] = 1
    out[a > s + gap] = 2
    return out


def cut_sides(u, e, ma, mb, p, ball=CUT_BALL):
    """Local partition implied by cutting at p: remove mesh vertices within `ball` of p; return
    labels (1 = connected to end ma, 2 = to end mb, 0 = other / removed) or None if the ends stay
    connected (p is not a cut)."""
    n = len(u)
    keep = np.linalg.norm(u - p, axis=1) > ball
    ee = e[keep[e[:, 0]] & keep[e[:, 1]]]
    M = coo_matrix((np.ones(len(ee)), (ee[:, 0], ee[:, 1])), shape=(n, n)).tocsr()
    _, lab = connected_components(M, directed=False)
    tr = cKDTree(u[keep])
    kid = np.nonzero(keep)[0]
    ia, ib = kid[tr.query(ma)[1]], kid[tr.query(mb)[1]]
    if lab[ia] == lab[ib]:
        return None
    out = np.zeros(n, np.int8)
    out[(lab == lab[ia]) & keep] = 1
    out[(lab == lab[ib]) & keep] = 2
    return out


def render_cand(u, f_local, lab, p, half=CAND_BOX):
    """u: local vertices, f_local: local faces, lab: side label per vertex."""
    lo, hi = p - half, p + half
    pts, nrm, fi = S.surface_samples(u, f_local, lo, hi, step_nm=30)
    vl = lab[f_local[fi, 0]]
    col = np.array([[170, 170, 170], [225, 35, 35], [35, 85, 225]], float)[vl]
    zm = [S.shaded_image(pts, nrm, ax, lo, hi, size=560, base=col, marks=[(p, "X", (0, 170, 0))])
          for ax in ((0, 1), (0, 2), (1, 2))]
    B = Image.new("RGB", (1680, 560), "white")
    for i, im in enumerate(zm):
        B.paste(im, (560 * i, 0))
    return B


def render_em_cand(world, root, lu, lab, p, half=2000.0, dzs=(-160.0, 0.0, 160.0)):
    """EM sections around candidate p: the root's mask outlined/tinted by the side each part falls on
    (red / blue as in the mesh views; grey = within the removed ball / elsewhere)."""
    from scipy import ndimage as ndi
    tr = cKDTree(lu)
    tiles = []
    for dz in dzs:
        cc = np.asarray(p, float) + [0, 0, dz]
        box = [[cc[0] - half, cc[1] - half, cc[2]], [cc[0] + half, cc[1] + half, cc[2] + 40]]
        E = world.em(box, (16, 16, 40)).data_zyx[0].astype(float)
        sv = world.segmentation(box, (16, 16, 40))
        Sg = sv.data_zyx[0]
        h, w = min(E.shape[0], Sg.shape[0]), min(E.shape[1], Sg.shape[1])
        E, Sg = E[:h, :w], Sg[:h, :w]
        m = Sg == np.uint64(int(root))
        rgb = np.stack([E, E, E], -1)
        if m.any():
            iy, ix = np.nonzero(m)
            xyz = np.stack([sv.origin_nm_xyz[0] + (ix + 0.5) * 16, sv.origin_nm_xyz[1] + (iy + 0.5) * 16,
                            np.full(len(ix), cc[2] + 20)], 1)
            d, k = tr.query(xyz)
            side = np.where(d < 1500, lab[k], 0)
            colors = np.array([[150, 150, 150], [255, 40, 40], [40, 90, 255]], float)
            tint = colors[side]
            rgb[iy, ix] = rgb[iy, ix] * 0.6 + tint * 0.4
            edge = m & ~ndi.binary_erosion(m)
            ey, ex = np.nonzero(edge)
            sm = np.zeros(m.shape, np.int8)
            sm[iy, ix] = side
            rgb[ey, ex] = colors[sm[ey, ex]]
        cy, cx = h // 2, w // 2
        rgb[cy, max(cx - 6, 0):cx - 2] = [0, 220, 0]
        rgb[cy, cx + 3:cx + 7] = [0, 220, 0]
        rgb[max(cy - 6, 0):cy - 2, cx] = [0, 220, 0]
        rgb[cy + 3:cy + 7, cx] = [0, 220, 0]
        im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((2 * w, 2 * h))
        tiles.append(im)
    W = Image.new("RGB", (sum(t.width for t in tiles) + 8 * len(tiles), max(t.height for t in tiles)), "white")
    x = 0
    for t in tiles:
        W.paste(t, (x, 0))
        x += t.width + 8
    return W


def ask_mc(llm, ims1, ims2, log, n_samples=2, effort="medium", ems=None):
    content = [{"type": "text", "text": "Image 1: whole segment (left x-y, right x-z), window outlined in green."},
               S.img_block(S.png(ims1[0])),
               {"type": "text", "text": "Image 2: the 40 um window (x-y, x-z), red/blue = the two sides, numbered "
                                        "points along the path from the red to the blue side."},
               S.img_block(S.png(ims1[1]))]
    for i, im in enumerate(ims2):
        content += [{"type": "text", "text": f"Candidate {i + 1}: 24 um close-up (x-y, x-z, y-z) of the cut at "
                                             "the green X. Colours show what this cut would separate locally: "
                                             "red = stays with the red side, blue = goes with the blue side, "
                                             "grey = other parts of the segment in the box."},
                    S.img_block(S.png(im))]
        if ems is not None and ems[i] is not None:
            content += [{"type": "text", "text": f"Candidate {i + 1}, EM: three sections 160 nm apart through the "
                                                 "cut point (green cross at the centre), 4 x 4 um each. The "
                                                 "segment is tinted and outlined in the colour of the side each "
                                                 "part would fall on (grey = at the cut). Look for a membrane "
                                                 "between red and blue profiles (two cells touching) versus "
                                                 "continuous cytoplasm (one cell)."},
                        S.img_block(S.png(ems[i]))]
    content.append({"type": "text", "text": "CUT PLACEMENT STEP. Two different cells are probably joined in this "
                                            "window. Which candidate cut separates them correctly, at the place where "
                                            "the two cells meet: red and blue each a coherent piece of one cell, "
                                            "the cut at the junction between them? Brief reasoning, then the JSON line "
                                            '{"merge": <0-100>, "point": <candidate number>}.'})
    out = []
    for _ in range(n_samples):
        try:
            msg = llm.messages.create(
                model=MODEL, max_tokens=3000, output_config={"effort": effort},
                system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": content}])
            txt = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            u = msg.usage
            log(f"mc llm: {txt.strip()[-500:]} | in={u.input_tokens} out={u.output_tokens}")
            m = re.findall(r"\{[^{}]*\}", txt)
            if m:
                out.append(int(json.loads(m[-1]).get("point", 0) or 0))
        except Exception as e:  # noqa: BLE001
            log(f"mc llm error {e!r}"[:300])
    return out


def render_zoom(v, f, pos, sideU, labels_pts, lo, hi):
    zp, zn, _ = S.surface_samples(v, f, lo, hi, step_nm=20)
    zc = None   # depth colouring (side colours from L2 centroids are wrong at this scale)
    labs = [(q, str(i + 1), (0, 120, 0)) for i, q in enumerate(labels_pts)]
    zm = [S.shaded_image(zp, zn, ax, lo, hi, size=640, base=zc, labels=labs)
          for ax in ((0, 1), (0, 2), (1, 2))]
    B = Image.new("RGB", (1280, 640), "white")
    B.paste(zm[0], (0, 0))
    B.paste(zm[1], (640, 0))
    return B, zm[2]


def ask_zoom(llm, ims, nlab, log, n_samples=2, effort="medium"):
    content = [{"type": "text", "text": "ZOOM STEP. You already judged that two different cells are probably "
                                        "joined in the window. Image 1: a close-up (left x-y, right x-z) "
                                        "around the place you chose, coloured by depth (no red/blue here: at this scale the side "
                                        "colours would be unreliable), with numbered points 1-" + str(nlab) +
                                        " every 1 um along the path; point 1 is on the red side, the last "
                                        "point on the blue side."},
               S.img_block(S.png(ims[0])),
               {"type": "text", "text": "Image 2: the same close-up, y-z view."},
               S.img_block(S.png(ims[1])),
               {"type": "text", "text": "Which numbered point is exactly where the two cells meet, i.e. where "
                                        "the cut should go? Brief reasoning, then the JSON line "
                                        '{"merge": <0-100>, "point": <label number>}.'}]
    out = []
    for _ in range(n_samples):
        try:
            msg = llm.messages.create(
                model=MODEL, max_tokens=3000, output_config={"effort": effort},
                system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": content}])
            txt = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            u = msg.usage
            log(f"zoom llm: {txt.strip()[-500:]} | in={u.input_tokens} out={u.output_tokens}")
            m = re.findall(r"\{[^{}]*\}", txt)
            if m:
                out.append(int(json.loads(m[-1]).get("point", 0) or 0))
        except Exception as e:  # noqa: BLE001
            log(f"zoom llm error {e!r}"[:300])
    return out
