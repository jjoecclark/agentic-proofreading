import sys, json, pickle, os, time
import numpy as np, networkx as nx
sys.path.insert(0, '/work/harness'); sys.path.insert(0, '/work')
from world_client import WorldClient
import soma, splitllm, splitwin
from scipy.spatial import cKDTree
toks = json.load(open('/work/world_tokens.json'))
def root_of(t):
    st = json.load(open(f'/work/tasks/{t}.json'))
    return [s for l in st['neuroglancer']['layers'] if l.get('type') == 'segmentation' for s in l['segments']][0]
def load(t):
    fn = f'/work/.tmp/dev/{t}.pkl'
    if os.path.exists(fn):
        return pickle.load(open(fn, 'rb'))
    w = WorldClient(token=toks[t]); root = root_of(t)
    v, f = splitllm.load_mesh(w, root)
    G, pos = soma.l2_nx(w, root)
    blobs, _ = soma.find_blobs(w, root, v, thr=1200.0)
    blobs = sorted(blobs, key=lambda b: -b['r'])
    d = dict(root=root, v=v, f=f, G=G, pos=pos, blobs=blobs)
    pickle.dump(d, open(fn, 'wb'))
    return d
def window(d):
    G, pos, blobs = d['G'], d['pos'], d['blobs']
    uv = None
    if 2 <= len(blobs) <= 4:
        A = blobs[0]; others = [b for b in blobs[1:] if np.linalg.norm(b['p'] - A['p']) >= 8000]
        if others:
            path = soma.soma_path(G, pos, A['p'], others[0]['p'])
            if path and len(path) >= 3:
                soma.pick_junction.G = G; soma.pick_junction.info = None
                j = soma.pick_junction(path, pos, A['p'], others[0]['p'], 'bridge')
                if getattr(soma.pick_junction, 'info', None):
                    uv = (path[j], path[j + 1])
    if uv is None:
        uv = splitwin.global_balanced(G)[:2]
    u, w_ = uv
    v, f = d['v'], d['f']
    pu, sideU = splitwin.side_walk(G, u, w_)
    pv, _ = splitwin.side_walk(G, w_, u)
    a, b = pos[pu[-1]], pos[pv[-1]]
    c = (pos[u] + pos[w_]) / 2
    tv = cKDTree(v)
    ma, mb = v[tv.query(a)[1]], v[tv.query(b)[1]]
    lo = np.minimum(np.minimum(ma, mb), c - 20000) - 3000
    hi = np.maximum(np.maximum(ma, mb), c + 20000) + 3000
    fine = splitwin.local_mesh_path(v, f, ma, mb, lo, hi)
    if fine is None:
        fine = pos[list(reversed(pu)) + list(pv)]
    return dict(uv=uv, c=c, ma=ma, mb=mb, fine=fine, sideU=sideU)
if __name__ == '__main__':
    for t in sys.argv[1:]:
        t0 = time.time(); d = load(t); W = window(d)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(W['fine'], axis=0), axis=1))]
        print(t, len(d['pos']), len(d['blobs']), 'fine len', round(arc[-1]), 'c', W['c'].round(), round(time.time() - t0, 1), flush=True)
