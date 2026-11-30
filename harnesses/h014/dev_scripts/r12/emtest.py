import sys, base64, io, re, random; sys.path.insert(0,'.')
from common import *
from emview import sheet
import anthropic
from concurrent.futures import ThreadPoolExecutor
cl = anthropic.Anthropic()
SYS = open(sys.argv[1]).read()
def ask(im, n=1):
    b = io.BytesIO(); im.save(b, 'PNG')
    msg = [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(b.getvalue()).decode()}},
        {"type": "text", "text": "Score this view. End with: SCORE: <0-100>"}]}]
    r = cl.messages.create(model="claude-opus-5-5", max_tokens=3000, system=[{"type": "text", "text": SYS, "cache_control": {"type": "ephemeral"}}],
                           messages=msg, output_config={"effort": "low"})
    txt = ''.join(c.text for c in r.content if c.type == 'text')
    m = re.findall(r'SCORE:\s*(\d+)', txt)
    return (int(m[-1]) if m else None), txt
gt = json.load(open('/work/harness/data/split_gt_r12.json'))
jobs = []
for t, g in gt.items():
    if not g['verified']: continue
    d = load(t); rng = random.Random(t + 'x')
    jobs.append((t, 'gt', g['c']))
    for k in range(2): jobs.append((t, 'rand', list(d['pos'][rng.randrange(len(d['pos']))])))
jobs = jobs[: int(sys.argv[2])] if len(sys.argv) > 2 else jobs
def f(j):
    t, k, c = j
    try:
        c = snap(t, c) or c
        im = sheet(t, c, 2000, 8, (-240, -120, 0, 120, 240))
        s, txt = ask(im)
        return t, k, s, txt[-300:]
    except Exception as e: return t, k, None, repr(e)[:200]
with ThreadPoolExecutor(6) as ex: R = list(ex.map(f, jobs))
json.dump(R, open(f'{C}/emtest_{sys.argv[3] if len(sys.argv)>3 else "x"}.json', 'w'))
for k in ('gt', 'rand'):
    s = [r[2] for r in R if r[1] == k and r[2] is not None]; print(k, len(s), sorted(s))
