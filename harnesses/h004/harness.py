"""FlyWire proofreading harness (v4 = h000 + large-contact veto + h003 multi-contact LLM check): mesh-contact rules + EM membrane evidence + a small LLM check.

2-segment tasks (contacts = mesh vertices within 60 nm, clustered at 1 um):
  - no contact          -> merge at the closest vertex pair (gap <= 6 um)
  - one contact          -> merge there, unless the contact is large (>= 140 vertices) -> none
  - several contacts     -> contacts whose interface is bright (ratio >= 0.88) are shown to Claude
                            (EM + tinted masks, 3 samples); merge at the best if mean P(same cell) >= 0.82
1-segment tasks: always none (no split locator found that beats the cost of false splits).
See NOTES.md and iface.py.
"""
import json
import time
import traceback

import numpy as np
from concurrent.futures import ThreadPoolExecutor

import geom
import iface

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


def merge_task(world, llm, workdir, segs, limits=None):
    a, b = segs
    va, vb = geom.mesh_vertices(world, a), geom.mesh_vertices(world, b)
    cl = geom.contacts(va, vb)
    info = {"nva": len(va), "nvb": len(vb), "ncl": len(cl), "sizes": [c["n"] for c in cl[:10]]}
    log(workdir, f"contacts {info}")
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
        cand = sorted([i for i, r in enumerate(ratios) if r is not None and r >= MULTI_RATIO],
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
        if best is None or bestp < MULTI_LLM:
            return dict(NONE, notes=json.dumps(info))
        c = top[best]["center"]
        sa, sb = geom.snap_to_segment(world, a, c), geom.snap_to_segment(world, b, c)
    if sa is None or sb is None:
        log(workdir, "snap failed")
        return dict(NONE, notes=json.dumps(info))
    return {"decision_version": "1", "action": "merge",
            "points_nm_xyz": [[float(x) for x in sa], [float(x) for x in sb]],
            "notes": json.dumps(info)}


def run(state, world, llm, workdir, limits):
    try:
        segs = [s for l in state["neuroglancer"]["layers"] if l.get("type") == "segmentation"
                for s in l.get("segments", [])]
        if len(segs) == 2:
            return merge_task(world, llm, workdir, segs, limits)
        return NONE
    except Exception:
        log(workdir, traceback.format_exc())
        return NONE
