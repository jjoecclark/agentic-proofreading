import json, sys, numpy as np, os
sys.path.insert(0,'/work'); sys.path.insert(0,'/work/harness')
from world_client import WorldClient
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
import geom
toks=json.load(open('/work/world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def f(tid):
    try:
        s=json.load(open(f'/work/tasks/{tid}.json')); w=WorldClient(token=toks[tid])
        r=int(s['neuroglancer']['layers'][1]['segments'][0])
        v=geom.mesh_vertices(w,r)
        d=np.load(f'/work/.tmp/l2/{tid}.npz'); pos=d['pos0']; ap=d['ap0']
        dist,_=cKDTree(v).query(pos)
        dist[ap]=0
        np.save(f'/work/.tmp/l2/{tid}_thick.npy',dist)
        return tid
    except Exception as e:
        return repr(e)
tids=[t for t,k in labels.items() if k in ('split','no_split')]
with ThreadPoolExecutor(8) as ex: print(list(ex.map(f,tids)))
