"""Two-soma split: Claude chooses among candidate partitions (round 8).

Candidates: L2 bridges on the shortest L2 path between the two somas. Consecutive bridges along an
unbranched cable give the same partition, so only "jumps" matter: where a side subtree joins the
path between bridges k_i and k_{i+1}, the cut is either just before the junction (k_i: the side
subtree goes with soma B) or just after it (k_{i+1}: it goes with soma A). Each candidate is rendered
as the whole mesh coloured by side (A red, B blue, cut marked), two projections, and Claude picks the
option that leaves two plausible separate neurons (or none).
"""
import json
import re

import networkx as nx
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

import splitllm as S

MODEL = "claude-opus-5-5"
MAX_OPTS = 8
MIN_JUMP_FRAC = 0.03
MIN_JUMP = 8
ZOOM_HALF = 15000.0

SYSTEM = """You are an expert FlyWire (adult Drosophila brain, FAFB EM) proofreader.

A single segment (root id) contains two soma-like blobs, i.e. it is very likely a false merge of
two different neurons. A proofreader is about to cut it with one split edit. You are shown several
candidate cuts. Each option shows the whole segment in two projections (left: x-y view, right: x-z
view; grid labelled in micrometres) coloured by the two pieces the cut would produce: RED = the
piece that keeps soma A, BLUE = the piece that keeps soma B. The green circle marks the cut. Each
option is one row of four panels: the whole segment (x-y, x-z), then a 30 um zoom around the cut
(x-y, x-z) with the same colours.

Choose the cut that a careful proofreader would make: the one where the two pieces each look like
a single, coherent neuron (one soma, its primary neurite, and an arbor that continues smoothly from
it), and where the cut sits at the place where one cell's neurite abnormally joins the other cell
(e.g. a neurite crossing or touching another one, a branch arriving from the wrong direction, two
parallel neurites fused). Bad cuts leave an arbor fragment attached to the wrong soma, chop a
neuron's own primary neurite off its soma, or split one coherent arbor in two.

Use the zoom panels: at the right cut, the red and blue neurites meet abnormally (they cross, touch
side by side, or one ends on the other), and each colour continues with a consistent calibre and
texture away from the cut. Two different neurons usually differ in calibre, smoothness and
branching style; a good cut puts each style entirely on one side.

Neurons in the fly brain are unipolar: the soma hangs on a thin primary neurite that leads into the
arbor; two somas of sister neurons often send their neurites side by side into overlapping arbors.

Answer with a short reason (2-4 sentences) then one JSON object on the last line:
{"best": <option number, or 0 if no option is a reasonable cut>, "confidence": <0-100>}
"""


def path_candidates(G, path):
    """Return [(k, sideA_nodes_count)] for bridges (path[k], path[k+1]) on the path, and the
    candidate list of (k, sizeA) at the jumps."""
    H = G.subgraph(nx.node_connected_component(G, path[0])).copy()
    n = H.number_of_nodes()
    on = {frozenset(e): i for i, e in enumerate(zip(path[:-1], path[1:]))}
    br = []
    for u, v in nx.bridges(H):
        k = on.get(frozenset((u, v)))
        if k is None:
            continue
        H.remove_edge(u, v)
        s = len(nx.node_connected_component(H, path[0]))
        H.add_edge(u, v)
        br.append((k, s))
    br.sort()
    thr = max(MIN_JUMP, MIN_JUMP_FRAC * n)
    cands = {}
    prev = None
    for k, s in br:
        if prev is not None and s - prev[1] >= thr:
            cands[prev[0]] = prev[1]
            cands[k] = s
        prev = (k, s)
    if not cands and br:
        k, s = max(br, key=lambda b: min(b[1], n - b[1]))
        cands[k] = s
    out = [(k, s) for k, s in cands.items() if min(s, n - s) >= max(MIN_JUMP, 0.05 * n)]
    out.sort(key=lambda c: -min(c[1], n - c[1]))
    return out[:MAX_OPTS], n


def side_nodes(G, path, k):
    H = G.subgraph(nx.node_connected_component(G, path[0])).copy()
    H.remove_edge(path[k], path[k + 1])
    return nx.node_connected_component(H, path[0])


def render_option(pts, nrm, near, lo, hi, sideA, mark, title, size=460, zpts=None, half=ZOOM_HALF):
    isA = np.isin(near, np.fromiter(sideA, int))
    col = np.where(isA[:, None], [[225, 35, 35]], [[35, 85, 225]])
    ims = [S.shaded_image(pts, nrm, ax, lo, hi, size=size, base=col,
                          marks=[(mark, "", (0, 170, 0))]) for ax in ((0, 1), (0, 2))]
    if zpts is not None:
        zp, zn, zA = zpts
        zl, zh = mark - half, mark + half
        zc = np.where(zA(sideA)[:, None], [[225, 35, 35]], [[35, 85, 225]])
        ims += [S.shaded_image(zp, zn, ax, zl, zh, size=size, base=zc,
                               marks=[(mark, "", (0, 170, 0))]) for ax in ((0, 1), (0, 2))]
    W = Image.new("RGB", (len(ims) * size, size + 22), "white")
    for i, im in enumerate(ims):
        W.paste(im, (i * size, 22))
    ImageDraw.Draw(W).text((6, 4), title, fill=(0, 0, 0))
    return W


def choose(llm, images, log, n_samples=2, effort="low"):
    content = []
    for i, im in enumerate(images):
        content.append({"type": "text", "text": f"Option {i + 1}:"})
        content.append(S.img_block(S.png(im)))
    content.append({"type": "text", "text": f"Options 1-{len(images)}. Which cut is right? "
                                            "Short reason, then the JSON line."})
    votes = []
    for _ in range(n_samples):
        try:
            msg = llm.messages.create(
                model=MODEL, max_tokens=2500, output_config={"effort": effort},
                system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": content}])
            txt = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            u = msg.usage
            log(f"partition llm: {txt.strip()[-500:]} | in={u.input_tokens} out={u.output_tokens}")
            m = re.findall(r"\{[^{}]*\}", txt)
            if m:
                j = json.loads(m[-1])
                votes.append((int(j.get("best", 0)), float(j.get("confidence", 0))))
        except Exception as e:  # noqa: BLE001
            log(f"partition llm error {e!r}"[:300])
    return votes


def locate(world, llm, root, v, f, G, pos, pa, pb, log):
    """Returns (path, k, info) of the chosen cut edge, or (None, None, info)."""
    import soma
    info = {}
    path = soma.soma_path(G, pos, pa, pb)
    if not path or len(path) < 3:
        return None, None, info
    cands, n = path_candidates(G, path)
    info["cands"] = [[int(k), int(s)] for k, s in cands]
    log(f"partition candidates {info['cands']} (n={n})")
    if not cands:
        return path, None, info
    lo, hi = v.min(0), v.max(0)
    pts, nrm, _ = S.surface_samples(v, f, lo, hi, step_nm=max((hi - lo).max() / 1300, 100))
    near = cKDTree(pos).query(pts)[1]
    ims = []
    for i, (k, s) in enumerate(cands):
        sa = side_nodes(G, path, k)
        mark = (pos[path[k]] + pos[path[k + 1]]) / 2
        zp, zn, _ = S.surface_samples(v, f, mark - ZOOM_HALF, mark + ZOOM_HALF, step_nm=40)
        znear = cKDTree(pos).query(zp)[1] if len(zp) else np.zeros(0, int)
        zA = (lambda sideA, znear=znear: np.isin(znear, np.fromiter(sideA, int)))
        ims.append(render_option(pts, nrm, near, lo, hi, sa, mark, f"Option {i + 1}: whole segment "
                                 "(x-y, x-z), then 30 um zoom on the cut (x-y, x-z)", zpts=(zp, zn, zA)))
    votes = choose(llm, ims, log)
    info["votes"] = votes
    if not votes:
        return path, None, info
    ch = [b for b, c in votes]
    best = max(set(ch), key=ch.count)
    conf = np.mean([c for b, c in votes if b == best]) if best else 0.0
    agree = ch.count(best) / len(votes)
    info["best"], info["conf"], info["agree"] = best, float(conf), agree
    if best < 1 or best > len(cands):
        return path, None, info
    return path, cands[best - 1][0], info
