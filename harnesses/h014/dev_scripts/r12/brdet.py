"""Bridge detector test: is the globally most balanced L2 bridge a junction between two different cells?"""
import sys, io, base64, re; sys.path.insert(0,'.')
from common import *
import networkx as nx, splitwin as SW, splitllm as S
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw
def render(t, half=8000, ctx=30000):
    d = load(t); G = d['G']; pos = d['pos']; v, f = d['v'], d['f']
    gb = SW.global_balanced(G); u, w_ = gb[0], gb[1]
    H = G.copy(); H.remove_edge(u, w_); sideU = nx.node_connected_component(H, u)
    c = (pos[u] + pos[w_]) / 2
    tr = cKDTree(pos); Uarr = np.fromiter(sideU, int)
    out = []
    lo, hi = v.min(0), v.max(0)
    pts, nrm, _ = S.surface_samples(v, f, lo, hi, step_nm=max((hi - lo).max() / 1300, 100))
    col = np.where(np.isin(tr.query(pts)[1], Uarr)[:, None], [[225, 35, 35]], [[35, 85, 225]])
    ov = [S.shaded_image(pts, nrm, ax, lo, hi, size=520, base=col, marks=[(c, "", (0, 170, 0))]) for ax in ((0, 1), (0, 2))]
    A = Image.new("RGB", (1040, 520), "white"); A.paste(ov[0], (0, 0)); A.paste(ov[1], (520, 0)); out.append(A)
    for hh in (ctx, half):
        blo, bhi = c - hh, c + hh
        zp, zn, _ = S.surface_samples(v, f, blo, bhi, step_nm=40 if hh < 10000 else 80)
        zc = np.where(np.isin(tr.query(zp)[1], Uarr)[:, None], [[225, 35, 35]], [[35, 85, 225]])
        zm = [S.shaded_image(zp, zn, ax, blo, bhi, size=520, base=zc, marks=[(c, "", (0, 170, 0))]) for ax in ((0, 1), (0, 2), (1, 2))]
        B = Image.new("RGB", (1560, 520), "white")
        for i, im in enumerate(zm): B.paste(im, (520 * i, 0))
        out.append(B)
    return out, dict(u=int(u), v=int(w_), bal=int(gb[2]), n=int(gb[3]))
def b64(im):
    b = io.BytesIO(); im.save(b, 'PNG'); return base64.b64encode(b.getvalue()).decode()
def ask(cl, SYS, ims, effort='low', n=1):
    content = []
    for cap, im in zip(["Image 1: whole segment (x-y and x-z projections).", "Image 2: 60 um box around the green mark (x-y, x-z, y-z).", "Image 3: 16 um close-up around the green mark (x-y, x-z, y-z)."], ims):
        content += [{"type": "text", "text": cap}, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(im)}}]
    content.append({"type": "text", "text": "Answer in at most 4 short sentences, then the last line exactly: P: <0-100>"})
    res = []
    for _ in range(n):
        r = cl.messages.create(model="claude-opus-5-5", max_tokens=2500, system=[{"type": "text", "text": SYS, "cache_control": {"type": "ephemeral"}}],
                               messages=[{"role": "user", "content": content}], output_config={"effort": effort})
        txt = ''.join(x.text for x in r.content if x.type == 'text')
        m = re.findall(r'P:\s*(\d+)', txt); res.append((int(m[-1]) if m else None, txt[-400:]))
    return res
if __name__ == '__main__':
    import anthropic
    from concurrent.futures import ThreadPoolExecutor
    cl = anthropic.Anthropic(); SYS = open(sys.argv[1]).read(); tag = sys.argv[2]; nsamp = int(sys.argv[3])
    gt = json.load(open('/work/harness/data/split_gt_r12.json'))
    ns = [l.split()[0] for l in open(f'{C}/cache_ns.log') if int(l.split()[1]) >= 251]
    jobs = [(t, 'split') for t in tasks('split') if load(t).get('G') is not None] + [(t, 'no_split') for t in ns]
    if len(sys.argv) > 4: jobs = [j for j in jobs if j[0] in sys.argv[4].split(',')]
    def f(j):
        try:
            ims, info = render(j[0]); r = ask(cl, SYS, ims, n=nsamp)
            return j + (info, r)
        except Exception as e: return j + ({}, [(None, repr(e)[:200])])
    with ThreadPoolExecutor(8) as ex: R = list(ex.map(f, jobs))
    json.dump(R, open(f'{C}/brdet_{tag}.json', 'w'))
