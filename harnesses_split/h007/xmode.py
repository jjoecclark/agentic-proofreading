"""X-crossing detector: junctions where >= 4 substantial branches pair up into two straight-through
lines (one neurite crossing another and fused at the crossing, the classic X-shaped false merge)."""
from __future__ import annotations

import numpy as np

import geometry as geo


def _dir(jt, c, ci, d=3000.0):
    p = geo.walk_branch(jt, c, ci, d)
    v = p - jt.cl_pos[c]
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def x_junctions(jt, min_branch_nm=5000.0, cos_thr=-0.8):
    """Returns list of dict(c, pair1=(bi,bj), pair2=(bk,bl), br, score) sorted best first.
    Branch indices refer to geo.branches_of(jt, c) order."""
    out = []
    for c in jt.T.nodes:
        if jt.T.degree(c) < 4:
            continue
        br = geo.branches_of(jt, c)
        big = [i for i, b in enumerate(br) if b[2] >= min_branch_nm]
        if len(big) < 4:
            continue
        D = {i: _dir(jt, c, br[i][1]) for i in big}
        pairs = [(i, j, float(D[i] @ D[j])) for a, i in enumerate(big) for j in big[a + 1:]
                 if D[i] @ D[j] < cos_thr]
        best = None
        for a in range(len(pairs)):
            for b in range(a + 1, len(pairs)):
                p, q = pairs[a], pairs[b]
                if len({p[0], p[1], q[0], q[1]}) < 4:
                    continue
                arms = sorted([br[p[0]][2], br[p[1]][2], br[q[0]][2], br[q[1]][2]])
                straight = -(p[2] + q[2]) / 2
                score = np.log10(arms[0]) + 0.5 * np.log10(arms[1]) + straight
                if best is None or score > best["score"]:
                    best = dict(c=int(c), pair1=(p[0], p[1]), pair2=(q[0], q[1]), br=br, score=float(score),
                                arms=arms)
        if best:
            out.append(best)
    out.sort(key=lambda d: -d["score"])
    return out
