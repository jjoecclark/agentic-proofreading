import sys, json
from win import *
import anthropic
from concurrent.futures import ThreadPoolExecutor
llm = anthropic.Anthropic()
N = int(sys.argv[2]) if len(sys.argv) > 2 else 12
t = sys.argv[1]
uv = None
if len(sys.argv) > 3 and sys.argv[3] == 'soma':
    import soma as SM
    d, _ = load(t); G, pos = d['G'], d['pos']
    blobs = sorted(d['blobs'], key=lambda b: -b['r']); A = blobs[0]
    B = [b for b in blobs[1:] if np.linalg.norm(b['p'] - A['p']) >= 8000][0]
    path = SM.soma_path(G, pos, A['p'], B['p'])
    SM.pick_junction.G = G; j = SM.pick_junction(path, pos, A['p'], B['p'], 'bridge'); uv = (path[j], path[j+1])
W = window(t, uv)
ss, tiles, LG = splitgrid.build(W['v'], W['f'], W['fine'], W['arc'], W['ma'], W['mb'], W['lo'], W['hi'])
png = splitllm.png(splitgrid.sheet(tiles))
logs = []
with ThreadPoolExecutor(6) as ex:
    res = list(ex.map(lambda _: splitgrid.ask1(llm, png, len(ss), logs.append), range(N)))
out = dict(t=t, ss=ss.tolist(), sb=float(W['sb']), L=float(W['arc'][-1]), res=res,
           ma=W['ma'].tolist(), mb=W['mb'].tolist())
json.dump(out, open(f'grid_{t}' + ('_soma' if uv is not None else '') + '.json', 'w'))
print(t, 'sb', round(W['sb']), [ (r or {}).get('best') for r in res])
