import json, sys, numpy as np
sys.path.insert(0,'/work'); sys.path.insert(0,'/work/harness')
from world_client import WorldClient
import geom
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
toks=json.load(open('/work/world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def endness(tree, v, c, r):
    idx=tree.query_ball_point(c, r)
    if len(idx)<5: return [len(idx),0,0]
    V=v[idx]-c
    off=np.linalg.norm(V.mean(0))/r
    u,s,vt=np.linalg.svd(V-V.mean(0),full_matrices=False)
    pr=V@vt[0]
    asym=abs(np.mean(np.sign(pr)))  # 1 if all one side
    return [len(idx),off,asym]
def f(tid):
    try:
        s=json.load(open(f'/work/tasks/{tid}.json'))
        w=WorldClient(token=toks[tid])
        a,b=[int(x) for x in s['neuroglancer']['layers'][1]['segments']]
        va,vb=geom.mesh_vertices(w,a),geom.mesh_vertices(w,b)
        cl=geom.contacts(va,vb)
        ta,tb=cKDTree(va),cKDTree(vb)
        rows=[]
        for k,c in enumerate(cl[:15]):
            ctr=c['center']
            feats={'k':k,'n':c['n'],'ext':float(np.linalg.norm(c['extent']))}
            for r in (1000,2000,4000):
                feats[f'A{r}']=endness(ta,va,ctr,r); feats[f'B{r}']=endness(tb,vb,ctr,r)
            rows.append(feats)
        return {'tid':tid,'kind':labels[tid],'nva':len(va),'nvb':len(vb),'ncl':len(cl),'rows':rows}
    except Exception as e:
        return {'tid':tid,'err':repr(e)}
tids=[t for t,k in labels.items() if k in ('merge','no_merge')]
with ThreadPoolExecutor(8) as ex: res=list(ex.map(f,tids))
json.dump(res,open('/work/.tmp/clfeat.json','w'),default=float)
