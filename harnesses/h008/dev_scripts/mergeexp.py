import json, sys, time, numpy as np
sys.path.insert(0,'/work')
from world_client import WorldClient
from scipy.spatial import cKDTree
toks=json.load(open('/work/world_tokens.json'))
for tid in sys.argv[1:]:
    s=json.load(open(f'/work/tasks/{tid}.json'))
    w=WorldClient(token=toks[tid])
    segs=[int(x) for x in s['neuroglancer']['layers'][1]['segments']]
    t=time.time()
    ms=[w.mesh(r) for r in segs]
    print(tid, 'mesh time', time.time()-t, [len(m.vertices_nm_xyz) for m in ms])
    a,b=ms[0].vertices_nm_xyz, ms[1].vertices_nm_xyz
    tr=cKDTree(b); d,i=tr.query(a)
    print(' min dist', d.min(), 'n<100', (d<100).sum(), 'n<300',(d<300).sum())
    j=d.argmin(); print(' at', a[j], b[i[j]])
    close=a[d<200]
    if len(close):
        print(' spread of close pts', close.min(0), close.max(0))
