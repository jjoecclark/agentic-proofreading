"""Interface (membrane) evidence at a contact between two segments A and B.

Physics: two different cells touch across a cell membrane, so EM voxels on the A|B segmentation
boundary are dark. A neuron that the segmentation cut in two has no membrane at the cut, so the
boundary voxels are as bright as the cytoplasm. `boundary_ratio` = mean EM intensity of in-plane
A|B boundary voxels / mean intensity of all A and B voxels in a 2 x 2 x 0.8 um box (16 nm, 40 nm).
Train: no_merge contacts median 0.72, 99th pct 0.93; true merge sites mostly 0.8-1.05.
"""
import base64
import io
import json
import re

import numpy as np
from PIL import Image

PROMPT = None


def boundary_ratio(world, a, b, center, half=(1000, 1000, 400)):
    c = np.asarray(center, float); h = np.asarray(half, float)
    box = [(c - h).tolist(), (c + h).tolist()]
    seg = world.segmentation(box, (16, 16, 40)).data_zyx
    em = world.em(box, (16, 16, 40)).data_zyx.astype(float)
    z, y, x = (min(s1, s2) for s1, s2 in zip(seg.shape, em.shape))
    seg, em = seg[:z, :y, :x], em[:z, :y, :x]
    A = seg == np.uint64(a); B = seg == np.uint64(b)
    valid = em > 0
    bA = np.zeros_like(A); bB = np.zeros_like(B)
    for ax in (1, 2):
        for s in (1, -1):
            bA |= A & np.roll(B, s, axis=ax)
            bB |= B & np.roll(A, s, axis=ax)
    bd = (bA | bB) & valid
    if bd.sum() < 5:
        return None
    ref = em[(A | B) & valid]
    if len(ref) < 10 or ref.mean() <= 0:
        return None
    return float(em[bd].mean() / ref.mean())


def render_pair(world, a, b, center, half_xy=700, nz=3, zhalf=6):
    """Rows = the nz sections where A and B touch most; left raw EM (8 nm), right tinted A red / B blue."""
    c = np.asarray(center, float); h = np.array([half_xy, half_xy, zhalf * 40.0])
    box = [(c - h).tolist(), (c + h).tolist()]
    em = world.em(box, (8, 8, 40)).data_zyx
    seg = world.segmentation(box, (16, 16, 40)).data_zyx
    seg = np.repeat(np.repeat(seg, 2, 1), 2, 2)
    Z, Y, X = (min(s1, s2) for s1, s2 in zip(em.shape, seg.shape))
    em, seg = em[:Z, :Y, :X], seg[:Z, :Y, :X]
    A = seg == np.uint64(a); B = seg == np.uint64(b)
    adj = []
    for z in range(Z):
        n = 0
        for ax in (0, 1):
            for s in (1, -1):
                n += int((A[z] & np.roll(B[z], s, ax)).sum())
        adj.append(n if em[z].mean() > 5 else -1)
    zs = sorted(np.argsort(adj)[::-1][:nz])
    rows = []
    for z in zs:
        g = em[z].astype(float)
        rgb = np.stack([g] * 3, -1)
        t = rgb.copy()
        t[A[z]] = t[A[z]] * 0.55 + np.array([255, 0, 0]) * 0.45
        t[B[z]] = t[B[z]] * 0.55 + np.array([0, 90, 255]) * 0.45
        sep = np.full((g.shape[0], 6, 3), 255.0)
        rows.append(np.concatenate([rgb, sep, t], 1))
        rows.append(np.full((6, rows[-1].shape[1], 3), 255.0))
    img = np.concatenate(rows[:-1], 0).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(img)
    im = im.resize((im.width * 2, im.height * 2), Image.BICUBIC)
    bio = io.BytesIO(); im.save(bio, "PNG")
    return bio.getvalue()


def same_cell_prob(llm, png, log=print):
    """One low-effort Claude call; returns same_cell_probability or None."""
    global PROMPT
    if PROMPT is None:
        PROMPT = open(__file__.rsplit("/", 1)[0] + "/prompt_membrane.txt").read()
    try:
        msg = llm.messages.create(
            model="claude-opus-5-5", max_tokens=1200, output_config={"effort": "low"},
            system=[{"type": "text", "text": PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.b64encode(png).decode()}},
                {"type": "text", "text": "Answer with the JSON only."}]}])
        txt = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        m = re.search(r'"same_cell_probability"\s*:\s*([0-9.]+)', txt)
        log(f"llm: {txt.strip()[:200]} usage in={msg.usage.input_tokens} "
            f"cache_read={msg.usage.cache_read_input_tokens} out={msg.usage.output_tokens}")
        return float(m.group(1)) if m else None
    except Exception as e:  # budget (402) or other API errors -> no evidence
        log(f"llm error: {e!r}"[:300])
        return None


def render_pair_v2(world, a, b, center, half_xy=900, nz=4, zhalf=8):
    """Rows = nz sections with most A|B adjacency (spread out); left raw EM 8 nm, right the same EM
    with thin outlines of A (red) and B (blue) so the interface pixels stay visible."""
    from scipy import ndimage as ndi
    c = np.asarray(center, float); h = np.array([half_xy, half_xy, zhalf * 40.0])
    box = [(c - h).tolist(), (c + h).tolist()]
    em = world.em(box, (8, 8, 40)).data_zyx
    seg = world.segmentation(box, (16, 16, 40)).data_zyx
    seg = np.repeat(np.repeat(seg, 2, 1), 2, 2)
    Z, Y, X = (min(s1, s2) for s1, s2 in zip(em.shape, seg.shape))
    em, seg = em[:Z, :Y, :X], seg[:Z, :Y, :X]
    A = seg == np.uint64(a); B = seg == np.uint64(b)
    adj = []
    for z in range(Z):
        n = 0
        for ax in (0, 1):
            for s in (2, -2):
                n += int((A[z] & np.roll(B[z], s, ax)).sum())
        adj.append(n if em[z].mean() > 5 else -1)
    adj = np.array(adj)
    zs = []
    for z in np.argsort(adj)[::-1]:
        if adj[z] <= 0 or len(zs) >= nz:
            break
        if all(abs(z - q) >= 2 for q in zs):
            zs.append(int(z))
    if not zs:
        zs = [Z // 2]
    zs.sort()
    rows = []
    for z in zs:
        g = em[z].astype(float)
        rgb = np.stack([g] * 3, -1)
        t = rgb.copy()
        for M, col in ((A[z], (255, 40, 40)), (B[z], (40, 120, 255))):
            edge = M & ~ndi.binary_erosion(M, iterations=1)
            t[edge] = col
        sep = np.full((g.shape[0], 6, 3), 255.0)
        rows.append(np.concatenate([rgb, sep, t], 1))
        rows.append(np.full((6, rows[-1].shape[1], 3), 255.0))
    img = np.concatenate(rows[:-1], 0).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(img)
    if im.width < 900:
        im = im.resize((im.width * 2 if im.width * 2 <= 1000 else 1000,
                        int(im.height * (2 if im.width * 2 <= 1000 else 1000 / im.width))), Image.BICUBIC)
    bio = io.BytesIO(); im.save(bio, "PNG")
    return bio.getvalue()
