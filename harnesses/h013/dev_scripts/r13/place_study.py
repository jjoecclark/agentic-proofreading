import sys, json
sys.path.insert(0, '/work/harness')
from concurrent.futures import ThreadPoolExecutor
from feat import *; from cands2 import top_cands; from iface2 import interface
import geom
def one(t):
    d = load(t, mesh=True); G = graph(d); pos = d['pos']; c = np.array(GT[t]['c'])
    cs = top_cands(G, pos, K=10)
    best = min(cs, key=lambda x: np.linalg.norm(x[3] - c))
    gd = np.linalg.norm(best[3] - c)
    if gd > 5000: return t, None
    m, a, b, mid = best
    w = world(t); r = d['root']
    out = {'gd': gd}
    sa, sb = geom.snap_to_segment(w, r, pos[a]), geom.snap_to_segment(w, r, pos[b])
    out['L2'] = (sa, sb)
    I = interface(d['v'], pos[a], pos[b])
    if I is not None:
        p, n, k = I
        for off in (300, 700, 1200):
            out[f'IF{off}'] = (geom.snap_to_segment(w, r, p - off * n, half=(300, 300, 80)), geom.snap_to_segment(w, r, p + off * n, half=(300, 300, 80)))
        out['ifgd'] = np.linalg.norm(p - c)
    return t, out
ts = [t for t in tasks('split') if t in GT and len(load(t)['ids']) <= 3000]
res = {}
with ThreadPoolExecutor(8) as ex:
    for t, o in ex.map(one, ts):
        if o is None: continue
        res[t] = o
        print(t, 'gd %.1f' % (o['gd'] / 1000), 'ifgd %.1f' % (o.get('ifgd', -1000) / 1000), [k for k in o if k.startswith(('L2', 'IF')) and o[k][0] is not None and o[k][1] is not None], flush=True)
import pickle; pickle.dump(res, open('/work/.tmp/r13/place.pkl', 'wb'))
