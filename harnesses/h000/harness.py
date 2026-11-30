"""FlyWire proofreading harness (v1): deterministic mesh-contact rules, no LLM calls.

2-segment tasks: a pair of proofread neurons that synapse always touches in several places,
while a falsely split neuron's two pieces touch at most once (or not at all, when the split is
across a missing/misaligned section). So:
  - no mesh contact            -> merge at the closest pair of mesh vertices (if gap <= 6 um)
  - exactly one contact cluster -> merge at that contact
  - two or more contacts        -> none
1-segment tasks: always none (no split locator found that beats the cost of false splits).
"""
import json
import time
import traceback

import geom

NONE = {"decision_version": "1", "action": "none"}
MAX_GAP_NM = 6000.0


def log(workdir, msg):
    try:
        with open(workdir / "harness.log", "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
    except Exception:
        pass
    print(msg, flush=True)


def merge_task(world, workdir, segs):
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
        c = cl[0]["center"]
        sa, sb = geom.snap_to_segment(world, a, c), geom.snap_to_segment(world, b, c)
    else:
        return dict(NONE, notes=json.dumps(info))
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
            return merge_task(world, workdir, segs)
        return NONE
    except Exception:
        log(workdir, traceback.format_exc())
        return NONE
