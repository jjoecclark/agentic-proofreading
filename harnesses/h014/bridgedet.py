"""Round 12: bridge detector. Is the globally most balanced L2 bridge a junction between two cells?

Renders the whole segment and two close-ups (60 um, 16 um) around the bridge, the two sides of the
bridge coloured red / blue (each mesh sample takes the side of its nearest L2 node), and asks Claude
for P(red and blue are two different cells joined here). Calibrated offline on train
(dev_scripts/r12/brdet.py, prompt_bridge.txt): 2-sample means, splits up to 92, no_split (>= 251 L2)
max 71; combined with the window score (splitwin) the no_split max is 68.3 and 13 non-soma splits
are >= 70.5.
"""
import base64
import io
import os
import re
from concurrent.futures import ThreadPoolExecutor

import networkx as nx
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

import splitllm as S

MODEL = "claude-opus-5-5"
SYSTEM = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt_bridge.txt")).read()
CAPS = ["Image 1: whole segment (x-y and x-z projections).",
        "Image 2: 60 um box around the green mark (x-y, x-z, y-z).",
        "Image 3: 16 um close-up around the green mark (x-y, x-z, y-z)."]


def render(v, f, G, pos, u, w_, half=8000.0, ctx=30000.0):
    H = G.copy()
    H.remove_edge(u, w_)
    Uarr = np.fromiter(nx.node_connected_component(H, u), int)
    c = (pos[u] + pos[w_]) / 2
    tr = cKDTree(pos)
    red, blue = [[225, 35, 35]], [[35, 85, 225]]
    lo, hi = v.min(0), v.max(0)
    pts, nrm, _ = S.surface_samples(v, f, lo, hi, step_nm=max((hi - lo).max() / 1300, 100))
    col = np.where(np.isin(tr.query(pts)[1], Uarr)[:, None], red, blue)
    ov = [S.shaded_image(pts, nrm, ax, lo, hi, size=520, base=col, marks=[(c, "", (0, 170, 0))])
          for ax in ((0, 1), (0, 2))]
    A = Image.new("RGB", (1040, 520), "white")
    A.paste(ov[0], (0, 0))
    A.paste(ov[1], (520, 0))
    out = [A]
    for hh in (ctx, half):
        blo, bhi = c - hh, c + hh
        zp, zn, _ = S.surface_samples(v, f, blo, bhi, step_nm=40 if hh < 10000 else 80)
        zc = np.where(np.isin(tr.query(zp)[1], Uarr)[:, None], red, blue)
        zm = [S.shaded_image(zp, zn, ax, blo, bhi, size=520, base=zc, marks=[(c, "", (0, 170, 0))])
              for ax in ((0, 1), (0, 2), (1, 2))]
        B = Image.new("RGB", (1560, 520), "white")
        for i, im in enumerate(zm):
            B.paste(im, (520 * i, 0))
        out.append(B)
    return out


def _b64(im):
    b = io.BytesIO()
    im.save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def score(llm, v, f, G, pos, u, w_, log, n_samples=3, effort="low"):
    """Mean P (0-100) over samples, list of samples; None if no sample parsed."""
    ims = render(v, f, G, pos, u, w_)
    content = []
    for cap, im in zip(CAPS, ims):
        content += [{"type": "text", "text": cap},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _b64(im)}}]
    content.append({"type": "text", "text": "Answer in at most 4 short sentences, then the last line exactly: P: <0-100>"})

    def one(_):
        try:
            r = llm.messages.create(model=MODEL, max_tokens=2500,
                                    system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                                    messages=[{"role": "user", "content": content}],
                                    output_config={"effort": effort})
            txt = "".join(x.text for x in r.content if x.type == "text")
            m = re.findall(r"P:\s*(\d+)", txt)
            return float(m[-1]) if m else None
        except Exception as e:  # noqa: BLE001
            log(f"bridgedet error {e!r}"[:200])
            return None
    with ThreadPoolExecutor(n_samples) as ex:
        res = [x for x in ex.map(one, range(n_samples)) if x is not None]
    return (float(np.mean(res)) if res else None), res


SCAN_STEP = 3000.0    # candidate bridges along the window path at least this far apart
SCAN_SAMPLES = 2    # round 14: 4 was tried and caused HTTP 402 (in-flight worst-case reservations > $2 per task); see NOTES


def scan_candidates(G, pos, path, u, w_, step=SCAN_STEP):
    """L2 bridges along the window path (L2 nodes), >= step apart; the global bridge (u, w_) always."""
    br = set(frozenset(e) for e in nx.bridges(G))
    out, last = [], None
    for a, b in zip(path[:-1], path[1:]):
        if frozenset((a, b)) not in br:
            continue
        m = (pos[a] + pos[b]) / 2
        isg = frozenset((a, b)) == frozenset((u, w_))
        if last is None or np.linalg.norm(m - last) >= step or isg:
            out.append((a, b, m, isg))
            last = m
    return out


def scan_pick(llm, v, f, G, pos, path, u, w_, log, n_samples=SCAN_SAMPLES):
    """Round 12 locator: bridgedet score of every candidate bridge along the window; pick the argmax of
    score + 0.5 * (neighbour scores) (breaks the frequent ties at 80); ties -> nearest the global bridge.
    Returns (point nm, info)."""
    cs = scan_candidates(G, pos, path, u, w_)
    if not cs:
        return None, {}

    def one(x):
        try:
            s, _ = score(llm, v, f, G, pos, x[0], x[1], log, n_samples=n_samples)
        except Exception as e:  # noqa: BLE001
            log(f"scan error {e!r}"[:200])
            s = None
        return s
    with ThreadPoolExecutor(4) as ex:
        sc = list(ex.map(one, cs))
    s = np.array([x if x is not None else 0.0 for x in sc], float)
    sm = s.copy()
    sm[1:] += 0.5 * s[:-1]
    sm[:-1] += 0.5 * s[1:]
    g = np.array([np.linalg.norm(c[2] - (pos[u] + pos[w_]) / 2) for c in cs])
    k = int(np.lexsort((g, -sm))[0])
    info = {"scan": [[round(float(x), 1), round(float(d) / 1000, 1)] for x, d in zip(s, g)], "scan_k": k}
    a, b = cs[k][0], cs[k][1]
    ia = path.index(a)
    info["scan_ab"] = [int(path[max(ia - 1, 0)]), int(b)]   # placement pair: node before a, and b
    info["scan_e"] = [int(a), int(b)]                        # the picked edge itself (round 13)
    return cs[k][2], info
