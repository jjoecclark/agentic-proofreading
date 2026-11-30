import json, sys, numpy as np, os, pickle
sys.path.insert(0,'/work'); sys.path.insert(0,'/work/harness')
from world_client import WorldClient
import geom
from concurrent.futures import ThreadPoolExecutor
toks=json.load(open('/work/world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def zsep(world,a,b,c,h=(1000,1000,600)):
    c=np.asarray(c,float); h=np.asarray(h,float)
    v=world.segmentation([(c-h).tolist(),(c+h).tolist()],(16,16,40)).data_zyx
    A=v==np.uint64(a); B=v==np.uint64(b)
    za=np.nonzero(A.any((1,2)))[0]; zb=np.nonzero(B.any((1,2)))[0]
    ca=A.sum((1,2)).astype(float); cb=B.sum((1,2)).astype(float)
    if ca.sum()==0 or cb.sum()==0: return None
    fa=np.cumsum(ca)/ca.sum(); fb=np.cumsum(cb)/cb.sum()
    # split after index s: A below fraction fa[s], B above 1-fb[s]
    s1=(fa+(1-fb))/2; s2=((1-fa)+fb)/2
    # overlap: z-slices containing both
    both=(ca>0)&(cb>0)
    return dict(sep=float(max(s1.max(),s2.max())), nboth=int(both.sum()), na=int(ca.sum()), nb=int(cb.sum()))
def f(tid):
    out=f'/work/.tmp/zsep/{tid}.pkl'
    if os.path.exists(out): return
    try:
        s=json.load(open(f'/work/tasks/{tid}.json'))
        w=WorldClient(token=toks[tid])
        a,b=[int(x) for x in s['neuroglancer']['layers'][1]['segments']]
        va,vb=geom.mesh_vertices(w,a),geom.mesh_vertices(w,b)
        cl=geom.contacts(va,vb,touch_nm=300.0,link=1000.0)
        res=[]
        for c in cl[:25]:
            z=zsep(w,a,b,c['center'])
            res.append(dict(n=c['n'],center=c['center'].tolist(),ext=c['extent'].tolist(),z=z))
        cl60=geom.contacts(va,vb)
        pickle.dump(dict(cl=res,ncl300=len(cl),cl60=[(c['n'],c['center'].tolist()) for c in cl60]),open(out,'wb'))
    except Exception as e:
        print(tid,repr(e),flush=True)
os.makedirs('/work/.tmp/zsep',exist_ok=True)
tids=[t for t,k in labels.items() if k in ('merge','no_merge')]
with ThreadPoolExecutor(24) as ex: list(ex.map(f,tids))
