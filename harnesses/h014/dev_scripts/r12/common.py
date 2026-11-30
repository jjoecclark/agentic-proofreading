import json, os, sys, pickle
import numpy as np
sys.path.insert(0, '/work/harness'); sys.path.insert(0, '/work')
from world_client import WorldClient
TOK = json.load(open('/work/world_tokens.json'))
LAB = dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
C = '/work/.tmp/r12'
def world(t): return WorldClient(token=TOK[t])
def root(t):
    s = json.load(open(f'/work/tasks/{t}.json'))
    return [x for l in s['neuroglancer']['layers'] if l.get('type') == 'segmentation' for x in l['segments']]
def tasks(kind): return sorted(t for t, k in LAB.items() if k == kind)
def load(t):
    p = f'{C}/{t}.pkl'
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    import soma, splitllm
    w = world(t); r = int(root(t)[0])
    g = w.l2_graph(r)
    d = {'root': r, 'n': len(g.l2_ids)}
    if d['n'] >= 251:
        G, pos = soma.l2_nx(w, r)
        v, f = splitllm.load_mesh(w, r)
        d.update(G=G, pos=pos, v=v, f=f)
    pickle.dump(d, open(p, 'wb'))
    return d
_kd = {}
def snap(t, p, w=None):
    import geom
    from scipy.spatial import cKDTree
    d = load(t)
    if t not in _kd: _kd[t] = cKDTree(d['v'])
    q = d['v'][_kd[t].query(p)[1]]
    r = geom.snap_to_segment(w or world(t), d['root'], q)
    return None if r is None else [float(c) for c in r]
