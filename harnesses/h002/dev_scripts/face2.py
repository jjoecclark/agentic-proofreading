import json, sys, numpy as np, os, pickle
sys.path.insert(0,'/work')
from world_client import WorldClient
from concurrent.futures import ThreadPoolExecutor
toks=json.load(open('/work/world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def faces(w,a,b,c,h=(1200,1200,800)):
    c=np.asarray(c,float); h=np.asarray(h,float)
    vol=w.segmentation([(c-h).tolist(),(c+h).tolist()],(16,16,40)); v=vol.data_zyx
    A=v==np.uint64(a); B=v==np.uint64(b)
    nz=len(v); blank=(v==0).mean((1,2))>0.98
    res=[]
    z=0
    for zb in range(nz-1):
        if blank[zb]: continue
        za=zb+1
        while za<nz and blank[za]: za+=1
        if za>=nz: break
        d=za-zb
        for X,Y,sx in ((A,B,1),(B,A,-1)):
            m=X[zb]&Y[za]&~X[za]&~Y[zb]
            n=int(m.sum())
            if n>=20:
                fa=int(X[zb].sum()); fb=int(Y[za].sum())
                yx=np.argwhere(m).mean(0)
                p=vol.origin_nm_xyz+np.array([yx[1]+.5,yx[0]+.5,zb+d/2+.5])*vol.resolution_nm_xyz
                res.append(dict(d=d,n=n,fx=fa,fy=fb,p=p.tolist(),x_cont=int((X[za]&m).sum())))
    return res
def f(t):
    out=f'/work/.tmp/face2/{t}.pkl'
    if os.path.exists(out): return
    d=pickle.load(open(f'/work/.tmp/zsep/{t}.pkl','rb'))
    s=json.load(open(f'/work/tasks/{t}.json')); w=WorldClient(token=toks[t])
    a,b=[int(x) for x in s['neuroglancer']['layers'][1]['segments']]
    r=[]
    for c in d['cl'][:25]:
        try: r.append(faces(w,a,b,c['center']))
        except Exception as e: r.append(repr(e))
    pickle.dump(r,open(out,'wb'))
os.makedirs('/work/.tmp/face2',exist_ok=True)
tids=[t for t,k in labels.items() if k in ('merge','no_merge')]
with ThreadPoolExecutor(32) as ex: list(ex.map(f,tids))
