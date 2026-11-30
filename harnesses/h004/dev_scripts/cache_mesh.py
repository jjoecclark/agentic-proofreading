import json, sys, numpy as np, os
sys.path.insert(0,'/work'); sys.path.insert(0,'/work/harness')
from world_client import WorldClient
from concurrent.futures import ThreadPoolExecutor
import geom
toks=json.load(open('/work/world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def f(tid):
    out=f'/work/.tmp/mesh/{tid}.npz'
    if os.path.exists(out): return
    try:
        s=json.load(open(f'/work/tasks/{tid}.json')); w=WorldClient(token=toks[tid])
        segs=s['neuroglancer']['layers'][1]['segments']
        np.savez(out, **{f'v{k}':geom.mesh_vertices(w,int(r)).astype(np.float32) for k,r in enumerate(segs)})
    except Exception as e: print(tid,e)
tids=[t for t,k in labels.items() if k in sys.argv[1].split(',')]
with ThreadPoolExecutor(8) as ex: list(ex.map(f,tids))
