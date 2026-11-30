import sys, json, os, re, io, base64, time
sys.path.insert(0, '/work/past_harnesses/h012')
import anthropic
from concurrent.futures import ThreadPoolExecutor
from feat import *; from cands2 import top_cands
import bridgedet as BD
llm = anthropic.Anthropic()
OUT = '/work/.tmp/r13/sc'; os.makedirs(OUT, exist_ok=True)
SYSTEM = open(sys.argv[2]).read() if len(sys.argv) > 2 else BD.SYSTEM
TAG = sys.argv[3] if len(sys.argv) > 3 else 'p0'
U = {'in': 0, 'out': 0, 'cr': 0, 'cw': 0}
def ask(ims, n=1):
    content = []
    for cap, im in zip(BD.CAPS, ims):
        content += [{"type": "text", "text": cap}, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": BD._b64(im)}}]
    content.append({"type": "text", "text": "Answer in at most 4 short sentences, then the last line exactly: P: <0-100>"})
    res = []
    for _ in range(n):
        for k in range(3):
            try:
                r = llm.messages.create(model='claude-opus-5-5', max_tokens=2500, system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                    messages=[{"role": "user", "content": content}], output_config={"effort": "low"})
                break
            except Exception as e:
                print('err', e); time.sleep(5); r = None
        if r is None: continue
        u = r.usage; U['in'] += u.input_tokens; U['out'] += u.output_tokens; U['cr'] += u.cache_read_input_tokens or 0; U['cw'] += u.cache_creation_input_tokens or 0
        txt = "".join(x.text for x in r.content if x.type == "text")
        m = re.findall(r"P:\s*(\d+)", txt); res.append(float(m[-1]) if m else None)
    return res
def do(t, K=5, n=1):
    p = f'{OUT}/{TAG}_{t}.json'
    if os.path.exists(p): return json.load(open(p))
    d = load(t, mesh=True); G = graph(d); pos = d['pos']
    cs = top_cands(G, pos, K=K)
    out = []
    for i, (m, a, b, c) in enumerate(cs):
        ims = BD.render(d['v'], d['f'], G, pos, a, b)
        if i < 5:
            for j, im in enumerate(ims): im.save(f'/work/.tmp/r13/sc/img_{t}_{i}_{j}.png')
        s = ask(ims, n)
        gd = float(np.linalg.norm(c - np.array(GT[t]['c']))) if t in GT else None
        out.append({'m': int(m), 'a': int(a), 'b': int(b), 'c': c.tolist(), 's': s, 'gd': gd})
    json.dump(out, open(p, 'w'))
    return out
if __name__ == '__main__':
    ts = open(sys.argv[1]).read().split()
    def f(t):
        try: return t, do(t)
        except Exception as e: return t, repr(e)
    with ThreadPoolExecutor(8) as ex:
        for t, o in ex.map(f, ts):
            if isinstance(o, str): print(t, o); continue
            print(t, LAB[t], [(x['s'], None if x['gd'] is None else round(x['gd'] / 1000, 1)) for x in o], flush=True)
    c = U['in'] * 4e-6 + U['out'] * 20e-6 + U['cr'] * 0.2e-6 + U['cw'] * 5e-6
    print('usage', U, 'usd %.2f' % c)
