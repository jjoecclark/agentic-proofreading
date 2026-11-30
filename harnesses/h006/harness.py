"""FlyWire proofreading harness (v6 = h005 + gap-face merge rule).

2-segment tasks (contacts = mesh vertices within 60 nm, clustered at 1 um):
  - either segment < 100 L2 nodes -> none (edit-task segments always have >= 100; task selection)
  - gap face (gapface.py): A's last and B's first z-section facing each other across missing
    sections overlap in xy (IoU >= 0.1) -> merge on the two faces (runs before the rules below)
  - no contact          -> merge at the closest vertex pair (gap <= 6 um)
  - one contact          -> merge there, unless the contact is large (>= 140 vertices) -> none
  - several contacts     -> contacts whose interface is bright (ratio >= 0.88) are shown to Claude
                            (EM + tinted masks, 3 samples); merge at the best if mean P(same cell) >= 0.82
                            If a segment has >= 8000 L2 nodes (never a proofread neuron) the pair is a
                            merge anyway: best LLM contact if >= 0.82, else the largest contact.
1-segment tasks: none (split locators tried: LLM 0/50, balanced bridge 0/8, neck cut 0/8; see NOTES).
"""
import json
import time
import traceback

import numpy as np
from concurrent.futures import ThreadPoolExecutor

import gapface
import geom
import iface
import split_heur

NONE = {"decision_version": "1", "action": "none"}
MAX_GAP_NM = 6000.0


def log(workdir, msg):
    try:
        with open(workdir / "harness.log", "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
    except Exception:
        pass
    print(msg, flush=True)


SINGLE_MAX_N = 140      # single contact with >= this many contact vertices -> side-by-side touch, none
MULTI_RATIO = 0.88      # multi-contact: contacts with a bright interface are LLM-checked
MULTI_LLM = 0.82        # mean same-cell probability (3 samples) needed to merge
MAX_CHECK = 3
MERGE_MIN_L2 = 100      # every train merge segment has >= 101 L2 nodes (task selection); no_merge down to 16
HUGE_L2 = 8000          # a segment this large is an unproofread agglomerate -> the pair is a merge


def merge_task(world, llm, workdir, segs, limits=None):
    a, b = segs
    na, nb = len(world.l2_graph(int(a)).l2_ids), len(world.l2_graph(int(b)).l2_ids)
    if min(na, nb) < MERGE_MIN_L2:
        log(workdir, f"small segment ({na}, {nb} L2) -> none")
        return dict(NONE, notes=json.dumps({"l2": [na, nb]}))
    va, vb = geom.mesh_vertices(world, a), geom.mesh_vertices(world, b)
    cl = geom.contacts(va, vb)
    info = {"nva": len(va), "nvb": len(vb), "ncl": len(cl), "sizes": [c["n"] for c in cl[:10]],
            "l2": [na, nb]}
    log(workdir, f"contacts {info}")
    try:
        gf = gapface.find_gap_face(world, a, b, va, vb, log=lambda m: log(workdir, m))
    except Exception:
        log(workdir, traceback.format_exc())
        gf = None
    if gf is not None:
        info["gapface"] = {"iou": round(gf["iou"], 3), "gap": gf["gap"]}
        return {"decision_version": "1", "action": "merge",
                "points_nm_xyz": [[float(x) for x in gf["pa"]], [float(x) for x in gf["pb"]]],
                "notes": json.dumps(info)}
    if len(cl) == 0:
        d, pa, pb = geom.closest_pair(va, vb)
        info["gap_nm"] = round(d)
        log(workdir, f"no contact; closest gap {d:.0f} nm at {pa} / {pb}")
        if d > MAX_GAP_NM:
            return dict(NONE, notes=json.dumps(info))
        sa, sb = geom.snap_to_segment(world, a, pa), geom.snap_to_segment(world, b, pb)
    elif len(cl) == 1:
        # A large single contact is two cells running side by side (train: no_merge FPs had 159/191
        # contact vertices; every single-contact merge hit had <= 121; merges with >= 202 were
        # too_far misses anyway, the join being elsewhere).
        if cl[0]["n"] >= SINGLE_MAX_N:
            log(workdir, f"single contact of {cl[0]['n']} vertices -> none")
            return dict(NONE, notes=json.dumps(info))
        c = cl[0]["center"]
        sa, sb = geom.snap_to_segment(world, a, c), geom.snap_to_segment(world, b, c)
    else:
        top = cl[:10]
        nl2 = max(na, nb)
        huge = nl2 >= HUGE_L2
        if huge:
            # proofread neurons are never this large (train no_merge max 4983 L2 nodes): a merge.
            log(workdir, f"huge segment ({nl2} L2) -> merge at the best contact")
        def rat(c):
            try:
                return iface.boundary_ratio(world, a, b, c["center"])
            except Exception as e:
                log(workdir, f"ratio error {e!r}")
                return None
        with ThreadPoolExecutor(5) as ex:
            ratios = list(ex.map(rat, top))
        info["ratios"] = [None if r is None else round(r, 3) for r in ratios]
        log(workdir, f"ratios {info['ratios']}")
        cand = sorted([i for i, r in enumerate(ratios) if r is not None and (huge or r >= MULTI_RATIO)],
                      key=lambda i: -ratios[i])[:MAX_CHECK]
        best, bestp = None, -1.0
        for i in cand:
            if limits is not None and limits.remaining_s() < 300:
                break
            try:
                png = iface.render_pair(world, a, b, top[i]["center"])
            except Exception as e:
                log(workdir, f"render error {e!r}")
                continue
            ps = [iface.same_cell_prob(llm, png, log=lambda m: log(workdir, m)) for _ in range(3)]
            ps = [p for p in ps if p is not None]
            p = float(np.mean(ps)) if ps else 0.0
            log(workdir, f"cluster {i} ratio {ratios[i]:.3f} llm {ps} -> {p:.3f}")
            if p > bestp:
                best, bestp = i, p
        info["llm"] = [best, round(bestp, 3)]
        if huge:
            if best is None or bestp < MULTI_LLM:
                best = 0   # no convincing contact: take the largest
        elif best is None or bestp < MULTI_LLM:
            return dict(NONE, notes=json.dumps(info))
        c = top[best]["center"]
        sa, sb = geom.snap_to_segment(world, a, c), geom.snap_to_segment(world, b, c)
    if sa is None or sb is None:
        log(workdir, "snap failed")
        return dict(NONE, notes=json.dumps(info))
    return {"decision_version": "1", "action": "merge",
            "points_nm_xyz": [[float(x) for x in sa], [float(x) for x in sb]],
            "notes": json.dumps(info)}


SPLIT_MIN_L2 = 251      # train: every split segment has >= 251 L2 nodes (task selection)
SPLIT_ENABLED = False   # LLM split pipeline: 0/50 on train (see NOTES) -> off
SPLIT_MIN_CONF = 2.0    # stage-1 confidence needed to emit a split


BIG_SPLIT_L2 = 2000     # train: >= 2000 L2 nodes is 8/50 split vs 0/200 no_split (largest no_split 1914)
SPLIT_METHOD = "off"    # "bridge" and "neck" both 0/8 on the big train splits (see NOTES)


def split_decision(world, llm, workdir, root, limits=None):
    g = world.l2_graph(int(root))
    n = len(g.l2_ids)
    info = {"n_l2": n}
    log(workdir, f"split task: {n} L2 nodes")
    if n < BIG_SPLIT_L2 or SPLIT_METHOD == "off":
        return dict(NONE, notes=json.dumps(info))
    try:
        if SPLIT_METHOD == "bridge":
            G = split_heur.l2_graph(world, root)
            bb = split_heur.balanced_bridge(G)
            log(workdir, f"balanced bridge {bb}")
            if bb is None:
                return dict(NONE, notes=json.dumps(info))
            u, v, su, nn = bb
            info["bridge"] = [int(su), int(nn)]
            out = split_heur.split_decision(world, root, G, u, v, None)
        else:
            out = neck_split(world, root, workdir, limits, info)
    except Exception:
        log(workdir, traceback.format_exc())
        out = None
    if out is None:
        return dict(NONE, notes=json.dumps(info))
    out["notes"] = json.dumps(info)
    return out


def neck_split(world, root, workdir, limits, info, max_s=900.0):
    import neck
    t0 = time.time()
    G, pos, ap = neck.build_graph(world, root)
    cands = neck.candidates_fast(G)
    info["ncand"] = len(cands)
    log(workdir, f"neck: {len(cands)} candidates")
    res = []

    def f(c):
        if time.time() - t0 > max_s:
            return None
        try:
            r = neck.analyze(world, root, G, pos, c[0], neck.components_without(G, c[0]))
            return r
        except Exception as e:  # noqa: BLE001
            log(workdir, f"neck error {e!r}")
            return None
    with ThreadPoolExecutor(6) as ex:
        res = [r for r in ex.map(f, cands) if r]
    if not res:
        return None
    b = min(res, key=lambda r: r["ratio"])
    info["neck"] = {"ratio": round(b["ratio"], 3), "cut": round(b["cut"]), "n_done": len(res)}
    log(workdir, f"neck best {info['neck']} at {b['cut_nm']}")
    return {"decision_version": "1", "action": "split",
            "sources_nm_xyz": [[float(x) for x in b["src"]]], "sinks_nm_xyz": [[float(x) for x in b["snk"]]]}


def run(state, world, llm, workdir, limits):
    try:
        segs = [s for l in state["neuroglancer"]["layers"] if l.get("type") == "segmentation"
                for s in l.get("segments", [])]
        if len(segs) == 2:
            return merge_task(world, llm, workdir, segs, limits)
        if len(segs) == 1:
            return split_decision(world, llm, workdir, segs[0], limits)
        return NONE
    except Exception:
        log(workdir, traceback.format_exc())
        return NONE
