"""Round 10: candidate-grid split locator.

Inside the window (fine mesh path from the red end to the blue end, ~30-40 um), candidate cut points
every GRID_STEP along the path. Each candidate gets a 7-um close-up (x-y, x-z, y-z shaded mesh), with
the segment coloured by the two pieces a 1-um ball cut there would produce (arc-position fallback when
the ball does not disconnect the ends). All tiles go on one numbered sheet; Claude names the best,
second and third candidate for the place where two cells meet. Votes 3/2/1 over several samples.
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

import splitllm as S
import splitwin

MODEL = "claude-opus-5-5"
GRID_STEP = 2000.0
GRID_END = 3000.0
TILE_HALF = 3500.0
TS = 260
INTERP = True   # round 11
NEIGHBOUR_SHIFT = False   # round 10: moved t_a68669f5 / t_97340ebf off the cut; off
REFINE = False   # round 10: tried; votes mostly 'middle', no measured gain
R_STEP = 1000.0
R_REACH = 3000.0
R_HALF = 2000.0
R_BALL = 500.0
SYSTEM2 = open(__import__("os").path.join(__import__("os").path.dirname(__file__), "prompt_grid2.txt")).read()
SYSTEM = open(__import__("os").path.join(__import__("os").path.dirname(__file__), "prompt_grid.txt")).read()


def tile(lu, lf, lab, p, half=TILE_HALF):
    lo, hi = p - half, p + half
    pts, nrm, fi = S.surface_samples(lu, lf, lo, hi, step_nm=25)
    col = np.array([[170, 170, 170], [225, 35, 35], [35, 85, 225]], float)[lab[lf[fi, 0]]] if len(fi) else None
    ims = [S.shaded_image(pts, nrm, ax, lo, hi, size=TS, base=col, marks=[(p, "", (0, 170, 0))])
           for ax in ((0, 1), (0, 2), (1, 2))]
    B = Image.new("RGB", (3 * TS + 8, TS), "white")
    for i, im in enumerate(ims):
        B.paste(im, (i * (TS + 4), 0))
    return B


def sheet(tiles):
    ncol = 2
    rows = (len(tiles) + 1) // 2
    tw, th = tiles[0].size
    G = Image.new("RGB", (ncol * (tw + 30), rows * (th + 24)), "white")
    D = ImageDraw.Draw(G)
    for i, t in enumerate(tiles):
        r, cc = divmod(i, ncol)
        x, y = cc * (tw + 30), r * (th + 24)
        D.text((x + 4, y + 4), f"#{i + 1}", fill=(0, 0, 0))
        G.paste(t, (x, y + 20))
    return G


def build(v, f, fine, arc, ma, mb, lo, hi, ss=None, half=TILE_HALF, ball=1000.0, G=None):
    lu, le, lf = splitwin.local_graph(v, f, lo, hi) if G is None else G
    if ss is None:
        ss = np.arange(GRID_END, arc[-1] - GRID_END + 1, GRID_STEP)
    tiles = []
    for s in ss:
        p = splitwin.at(fine, arc, s)
        lab = splitwin.cut_sides(lu, le, ma, mb, p, ball=ball)
        if lab is None:
            lab = splitwin.arc_sides(lu, fine, arc, s, gap=min(300.0, ball))
        tiles.append(tile(lu, lf, lab, p, half=half))
    return ss, tiles, (lu, le, lf)


def ask1(llm, png, n, log, effort="medium", system=None):
    content = [{"type": "text", "text": f"Candidates #1-#{n}, in order along the path from the red end of the "
                                        "window to the blue end."},
               S.img_block(png), {"type": "text", "text": "Answer as instructed."}]
    try:
        msg = llm.messages.create(
            model=MODEL, max_tokens=4000, output_config={"effort": effort},
            system=[{"type": "text", "text": system or SYSTEM, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": content}])
        txt = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        u = msg.usage
        log(f"grid llm: {txt.strip()[-300:]} | in={u.input_tokens} cr={u.cache_read_input_tokens} out={u.output_tokens}")
        m = re.findall(r"\{[^{}]*\}", txt)
        return json.loads(m[-1]) if m else None
    except Exception as e:  # noqa: BLE001
        log(f"grid llm error {e!r}"[:300])
        return None


def pick(llm, v, f, fine, arc, ma, mb, lo, hi, log, n_samples=3):
    """Returns (arc position of the chosen cut, info) or (None, info)."""
    ss, tiles, LG = build(v, f, fine, arc, ma, mb, lo, hi)
    info = {"grid_n": len(ss)}
    if len(ss) < 2:
        return None, info
    png = S.png(sheet(tiles))
    with ThreadPoolExecutor(n_samples) as ex:
        res = list(ex.map(lambda _: ask1(llm, png, len(ss), log), range(n_samples)))
    score = np.zeros(len(ss))
    confs = []
    for j in res:
        if not j:
            continue
        for key, w in (("best", 3.0), ("second", 2.0), ("third", 1.0)):
            try:
                k = int(j.get(key, 0) or 0)
            except Exception:  # noqa: BLE001
                continue
            if 1 <= k <= len(ss):
                score[k - 1] += w
        try:
            confs.append(float(j.get("confidence", 0)))
        except Exception:  # noqa: BLE001
            pass
    info["grid_votes"] = [round(x) for x in score]
    info["grid_conf"] = confs
    if score.max() <= 0:
        return None, info
    k = int(np.argmax(score))
    s = ss[k]
    if INTERP:   # round 11: vote-weighted position between the best tile and its stronger neighbour
        nb = [i for i in (k - 1, k + 1) if 0 <= i < len(ss)]
        if nb:
            n_ = max(nb, key=lambda i: score[i])
            s = (score[k] * ss[k] + score[n_] * ss[n_]) / (score[k] + score[n_])
    # shift toward a strong neighbour (the junction lies between two candidates)
    nb = [(score[i], ss[i]) for i in (k - 1, k + 1) if 0 <= i < len(ss)]
    if nb and NEIGHBOUR_SHIFT:
        sc, sn = max(nb)
        if sc >= 0.6 * score[k]:
            s = (score[k] * s + sc * sn) / (score[k] + sc)
    info["grid_k"] = k + 1
    info["grid_s"] = round(float(s))
    if REFINE:
        try:
            s2 = refine(llm, v, f, fine, arc, ma, mb, lo, hi, LG, s, log, n_samples, info)
            if s2 is not None:
                s = s2
        except Exception as e:  # noqa: BLE001
            log(f"refine error {e!r}"[:300])
    return float(s), info


def refine(llm, v, f, fine, arc, ma, mb, lo, hi, LG, s, log, n_samples, info):
    ss = np.arange(s - R_REACH, s + R_REACH + 1, R_STEP)
    ss = ss[(ss > 500) & (ss < arc[-1] - 500)]
    if len(ss) < 3:
        return None
    ss, tiles, _ = build(v, f, fine, arc, ma, mb, lo, hi, ss=ss, half=R_HALF, ball=R_BALL, G=LG)
    png = S.png(sheet(tiles))
    with ThreadPoolExecutor(n_samples) as ex:
        res = list(ex.map(lambda _: ask1(llm, png, len(ss), log, system=SYSTEM2), range(n_samples)))
    score = np.zeros(len(ss))
    for j in res:
        if not j:
            continue
        for key, w in (("best", 3.0), ("second", 2.0), ("third", 1.0)):
            try:
                k = int(j.get(key, 0) or 0)
            except Exception:  # noqa: BLE001
                continue
            if 1 <= k <= len(ss):
                score[k - 1] += w
    info["ref_votes"] = [round(x) for x in score]
    if score.max() <= 0:
        return None
    # prior toward the stage-1 point: ties go to the candidate nearest s
    k = max(range(len(ss)), key=lambda i: (score[i], -abs(ss[i] - s)))
    s2 = float(ss[k])
    info["ref_s"] = round(s2)
    return s2
