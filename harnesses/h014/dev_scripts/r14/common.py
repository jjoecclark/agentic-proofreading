import json, os, sys, pickle
import numpy as np
sys.path.insert(0, '/work/harness'); sys.path.insert(0, '/work')
from world_client import WorldClient
TOK = json.load(open('/work/world_tokens.json'))
LAB = dict(l.split() for l in open('/work/past_harnesses/h012/data/train_labels.txt'))
GT = json.load(open('/work/past_harnesses/h012/data/split_gt_r12.json'))
C = '/work/.tmp/r14'
def world(t): return WorldClient(token=TOK[t])
def root(t):
    s = json.load(open(f'/work/tasks/{t}.json'))
    return [x for l in s['neuroglancer']['layers'] if l.get('type') == 'segmentation' for x in l['segments']]
def tasks(kind): return sorted(t for t, k in LAB.items() if k == kind)
def load(t, mesh=False):
    p = f'{C}/{t}.pkl'
    d = pickle.load(open(p, 'rb')) if os.path.exists(p) else None
    if d is None:
        w = world(t); r = int(root(t)[0])
        g = w.l2_graph(r)
        ids = np.asarray(g.l2_ids, np.uint64)
        pos, ap = w.l2_positions(ids)
        d = {'root': r, 'ids': ids, 'edges': np.asarray(g.edges, np.uint64), 'pos': np.asarray(pos, float), 'approx': np.asarray(ap)}
        pickle.dump(d, open(p, 'wb'))
    if mesh and 'v' not in d:
        w = world(t); m = w.mesh(d['root'])
        d['v'] = np.asarray(m.vertices_nm_xyz); d['f'] = np.asarray(m.faces)
        pickle.dump(d, open(p, 'wb'))
    return d
