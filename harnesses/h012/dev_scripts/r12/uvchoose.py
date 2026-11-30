import sys, io, base64, re; sys.path.insert(0,'.')
from common import *
import networkx as nx, splitwin as SW, splitllm as S
from scipy.spatial import cKDTree
from PIL import Image
from brdet import b64
import anthropic
cl = anthropic.Anthropic()
SYS = open('p_uv1.txt').read()
def render(t, half=6000):
    d = load(t); G = d['G']; pos = d['pos']; v, f = d['v'], d['f']
    gb = SW.global_balanced(G); u, w_ = gb[0], gb[1]
    H = G.copy(); H.remove_edge(u, w_); Uarr = np.fromiter(nx.node_connected_component(H, u), int)
    c = (pos[u] + pos[w_]) / 2; tr = cKDTree(pos)
    blo, bhi = c - half, c + half
    zp, zn, _ = S.surface_samples(v, f, blo, bhi, step_nm=30)
    zc = np.where(np.isin(tr.query(zp)[1], Uarr)[:, None], [[225, 35, 35]], [[35, 85, 225]])
    mk = [(pos[u], "A", (0, 160, 0)), (pos[w_], "B", (230, 130, 0))]
    zm = [S.shaded_image(zp, zn, ax, blo, bhi, size=560, base=zc, marks=mk) for ax in ((0, 1), (0, 2), (1, 2))]
    B = Image.new("RGB", (1680, 560), "white")
    for i, im in enumerate(zm): B.paste(im, (560 * i, 0))
    return B
def ask(im, n=3):
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(im)}},
               {"type": "text", "text": "One short sentence, then the last line exactly: ANSWER: A or ANSWER: B"}]
    out = []
    for _ in range(n):
        r = cl.messages.create(model="claude-opus-5-5", max_tokens=2000, system=[{"type": "text", "text": SYS, "cache_control": {"type": "ephemeral"}}],
                               messages=[{"role": "user", "content": content}], output_config={"effort": "low"})
        txt = ''.join(x.text for x in r.content if x.type == 'text'); m = re.findall(r'ANSWER:\s*([AB])', txt)
        out.append(m[-1] if m else None)
    return out
if __name__ == '__main__':
    from concurrent.futures import ThreadPoolExecutor
    truth = {'t_33ce0fba': 'A', 't_7b919fc3': 'A', 't_e480ed69': 'A', 't_f230a32a': 'A', 't_93c3dd16': 'B', 't_97340ebf': 'B', 't_0df0b3e5': 'AB', 't_3e4ba717': 'AB'}
    def f(t): return t, ask(render(t))
    with ThreadPoolExecutor(8) as ex:
        for t, a in ex.map(f, truth): print(t, truth[t], a)
