import sys
sys.path.insert(0, '/work/feedback/rejected/h010/harness')
from common import *
import soma, splitllm, splitwin, splitgrid
from scipy.spatial import cKDTree

def load(t):
    s, segs, w = task(t); root = segs[0]
    def f():
        v, mf = splitllm.load_mesh(w, root)
        G, pos = soma.l2_nx(w, root)
        return dict(v=v, f=mf, G=G, pos=pos, root=root)
    return cache(t + '_g', f) if not os.path.exists(f'/work/.tmp/r11/cache/{t}.pkl') else cache(t, None), w

def window(t, uv=None):
    d, w = load(t)
    v, f, G, pos = d['v'], d['f'], d['G'], d['pos']
    if uv is None:
        gb = splitwin.global_balanced(G); uv = gb[:2]
    u, w_ = uv
    pu, sideU = splitwin.side_walk(G, u, w_)
    pv, _ = splitwin.side_walk(G, w_, u)
    a, b = pos[pu[-1]], pos[pv[-1]]
    c = (pos[u] + pos[w_]) / 2
    tv = cKDTree(v)
    ma, mb = v[tv.query(a)[1]], v[tv.query(b)[1]]
    lo = np.minimum(np.minimum(ma, mb), c - splitwin.WIN_HALF) - 3000
    hi = np.maximum(np.maximum(ma, mb), c + splitwin.WIN_HALF) + 3000
    fine = splitwin.local_mesh_path(v, f, ma, mb, lo, hi)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
    sb = arc[int(np.argmin(np.linalg.norm(fine - c, axis=1)))]
    return dict(d=d, w=w, v=v, f=f, ma=ma, mb=mb, lo=lo, hi=hi, fine=fine, arc=arc, c=c, sb=sb)

if __name__ == '__main__':
    t = sys.argv[1]
    W = window(t)
    print(t, 'win len', round(W['arc'][-1]), 'bridge s', round(W['sb']))
    if len(sys.argv) > 2:
        q = np.array([float(x) for x in sys.argv[2].split(',')])
        dd = np.linalg.norm(W['fine'] - q, axis=1); k = int(np.argmin(dd))
        print('known point: arc', round(W['arc'][k]), 'dist to path', round(dd[k]))
    ss, tiles, LG = splitgrid.build(W['v'], W['f'], W['fine'], W['arc'], W['ma'], W['mb'], W['lo'], W['hi'])
    splitgrid.sheet(tiles).save(f'{t}_grid.png'); print('ss', ss)
