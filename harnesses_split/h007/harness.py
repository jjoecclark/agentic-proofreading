"""FlyWire false-merge split harness (v6). See NOTES.md.

run(): mesh -> voxel skeleton (geometry.py) -> path mode (pathmode.py): 3 parallel Claude reads of
gridded overview projections give a foreign point F, a main point M and a merge estimate; the cut lies
on the skeleton path F->M; Claude picks it on numbered path labels (+-15 um zoom, then +-5 um zoom);
source/sink = path points 1.2 um either side, snapped onto segment voxels (place.py).
Fallbacks: biggest-junction heuristic, then an L2-graph emergency split (always well-formed).
"""
from __future__ import annotations

import base64
import json
import re
import time
import traceback
from pathlib import Path

import numpy as np

import geometry as geo
import place
import render
from prompts import SYSTEM
from pathmode import _path_mode

MODEL = "claude-opus-5-5"
N_CAND = 12
N_SHORT = 4
N_JUNC = 10
OFFSET_NM = 1200.0


class Log:
    def __init__(self, workdir):
        self.f = open(Path(workdir) / "run.log", "a")
        self.t0 = time.time()

    def __call__(self, *a):
        s = f"[{time.time()-self.t0:7.1f}s] " + " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def _img(png):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                       "data": base64.b64encode(png).decode()}}


_WORKDIR = [Path(".")]


def _save(png, name):
    try:
        (_WORKDIR[0] / name).write_bytes(png)
    except Exception:  # noqa: BLE001
        pass


def _parse_json(text):
    m = re.findall(r"\{.*\}", text, re.S)
    for s in reversed(m):
        try:
            return json.loads(s)
        except Exception:  # noqa: BLE001
            continue
    return None


def ask(llm, content, log, max_tokens=3000, effort="medium"):
    msgs = [{"role": "user", "content": content}]
    r = llm.messages.create(
        model=MODEL, max_tokens=max_tokens,
        system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        messages=msgs, extra_body={"output_config": {"effort": effort}})
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    u = r.usage
    log(f"llm usage in={u.input_tokens} cache_r={getattr(u,'cache_read_input_tokens',0)} "
        f"cache_w={getattr(u,'cache_creation_input_tokens',0)} out={u.output_tokens}")
    log("llm text:", text[-1500:])
    return text


def candidates(jt, n=N_CAND, min_branch_nm=3000.0):
    out = []
    for c in jt.T.nodes:
        if jt.T.degree(c) < 3:
            continue
        br = geo.branches_of(jt, c)
        big = [b for b in br if b[2] >= min_branch_nm]
        if len(big) < 3:
            continue
        out.append(dict(c=int(c), score=br[2][2], br=br))
    out.sort(key=lambda d: -d["score"])
    # spatial non-max suppression (5 um)
    keep = []
    for d in out:
        p = jt.cl_pos[d["c"]]
        if all(np.linalg.norm(p - jt.cl_pos[k["c"]]) > 5000 for k in keep):
            keep.append(d)
        if len(keep) >= n:
            break
    return keep


def describe(jt, d, k):
    br = [b for b in d["br"] if b[2] >= 1000.0][:8]
    p = jt.cl_pos[d["c"]] / 1000
    s = ", ".join(f"{render.LETTERS[i]}={b[2]/1000:.0f}" for i, b in enumerate(br))
    return (f"candidate {k}: at ({p[0]:.0f},{p[1]:.0f},{p[2]:.0f}) um, local radius "
            f"{jt.cl_rad[d['c']]/1000:.1f} um, branches (cable um) {s}")


def make_points(world, root, jt, c, foreign, log):
    """foreign: set of branch indices (in branches_of order) that go to sources."""
    br = geo.branches_of(jt, c)
    srcs, snks = [], []
    for bi, (v, ci, size) in enumerate(br):
        if size < 1000.0 and bi not in foreign:
            continue
        if bi >= 8 and bi not in foreign:
            continue
        p = geo.walk_branch(jt, c, ci, OFFSET_NM)
        r = place.snap(world, root, p, log=log)
        if r is None:
            log(f"branch {bi}: snap failed")
            continue
        q, dist = r
        (srcs if bi in foreign else snks).append([float(x) for x in q])
    return srcs, snks


def run(state, world, llm, workdir, limits):
    log = Log(workdir)
    _WORKDIR[0] = Path(workdir)
    root = int(state["neuroglancer"]["layers"][1]["segments"][0])
    for L in state["neuroglancer"]["layers"]:
        if L.get("type") == "segmentation" and L.get("segments"):
            root = int(L["segments"][0])
    notes = []
    try:
        return _run(root, world, llm, workdir, limits, log, notes)
    except Exception as e:  # noqa: BLE001
        log("FATAL", traceback.format_exc())
        return _emergency(root, world, log, f"error {e}")


def _emergency(root, world, log, why):
    """Some well-formed split: two nearby points on the segment along the L2 graph."""
    try:
        g = world.l2_graph(root)
        pos, ap = world.l2_positions(g.l2_ids)
        import networkx as nx
        G = nx.Graph()
        G.add_edges_from((int(a), int(b)) for a, b in g.edges)
        deg = dict(G.degree())
        ids = [int(i) for i in g.l2_ids]
        k = int(np.argmax([deg.get(i, 0) for i in ids]))
        nb = next(iter(G.neighbors(ids[k])))
        j = ids.index(nb)
        a = place.snap(world, root, pos[k], log=log)
        b = place.snap(world, root, pos[j], log=log)
        if a and b:
            return {"decision_version": "1", "action": "split", "sources_nm_xyz": [list(map(float, a[0]))],
                    "sinks_nm_xyz": [list(map(float, b[0]))], "notes": "emergency: " + why}
    except Exception:  # noqa: BLE001
        log("emergency failed", traceback.format_exc())
    return {"decision_version": "1", "action": "split", "sources_nm_xyz": [[0, 0, 0]],
            "sinks_nm_xyz": [[1, 1, 1]], "notes": "failed: " + why}


def x_points(root, world, jt, x, log):
    c, br = x["c"], x["br"]
    srcs, snks = [], []
    for side, pr in ((srcs, x["pair1"]), (snks, x["pair2"])):
        for bi in pr:
            p = geo.walk_branch(jt, c, br[bi][1], OFFSET_NM)
            r = place.snap(world, root, p, log=log)
            if r is not None:
                side.append([float(v) for v in r[0]])
    if not srcs or not snks:
        return None
    return {"decision_version": "1", "action": "split", "sources_nm_xyz": srcs, "sinks_nm_xyz": snks,
            "notes": f"x mode at {np.round(jt.cl_pos[c]).tolist()}"}


def _run(root, world, llm, workdir, limits, log, notes):
    m = world.mesh(root)
    V = m.vertices_nm_xyz.astype(np.float64)
    log(f"mesh verts={len(V)}")
    skel = geo.build_skeleton(V, m.faces, log=log)
    jt = geo.build_jtree(skel)
    log(f"jtree clusters={jt.T.number_of_nodes()} loops={len(jt.loop_chains)} total={jt.total/1000:.0f}um")
    somas = geo.find_somas(skel)
    jt.faces = m.faces
    try:
        import meshpath
        t0 = time.time()
        skel.mg = meshpath.MeshGraph(V, m.faces)
        log(f"mesh graph verts={len(skel.mg.P)} comps={skel.mg.ncomp} links={len(skel.mg.link_gaps)} "
            f"t={time.time()-t0:.1f}s")
    except Exception:  # noqa: BLE001
        log("mesh graph failed", traceback.format_exc())
        skel.mg = None
    try:
        # v13: the largest skeleton junctions are marked (J0..) on the step-1 overviews
        jc = candidates(jt, n=N_JUNC) or candidates(jt, n=N_JUNC, min_branch_nm=1000.0)
        jt.junc = [np.asarray(jt.cl_pos[d["c"]], float) for d in jc]
        log(f"junctions: {[np.round(p/1000).astype(int).tolist() for p in jt.junc]}")
    except Exception:  # noqa: BLE001
        log("junction candidates failed", traceback.format_exc())
        jt.junc = []
    try:
        res = _path_mode(root, world, llm, V, skel, jt, somas, log)
        if res is not None:
            return res
    except Exception:  # noqa: BLE001
        log("path mode failed", traceback.format_exc())
    cands = candidates(jt)
    if not cands:
        cands = candidates(jt, min_branch_nm=0.0)
    if not cands:
        return _emergency(root, world, log, "no candidates")
    d = cands[0]
    srcs, snks = make_points(world, root, jt, d["c"], {2}, log)
    if not srcs or not snks:
        return _emergency(root, world, log, "placement failed")
    return {"decision_version": "1", "action": "split", "sources_nm_xyz": srcs, "sinks_nm_xyz": snks,
            "notes": "heuristic fallback"}
