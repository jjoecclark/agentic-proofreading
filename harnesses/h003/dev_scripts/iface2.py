import json, sys, numpy as np
sys.path.insert(0,'/work'); sys.path.insert(0,'/work/harness')
from world_client import WorldClient
import geom
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
toks=json.load(open('/work/world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def feats(seg,em,a,b):
    A=seg==np.uint64(a); B=seg==np.uint64(b)
    valid=em>0
    bA=np.zeros_like(A); bB=np.zeros_like(B)
    for ax in (1,2):
        for s in (1,-1):
            bA|=A&np.roll(B,s,axis=ax); bB|=B&np.roll(A,s,axis=ax)
    bd=(bA|bB)&valid
    if bd.sum()<5: return None
    # 2D distance from boundary per section
    near=np.zeros_like(A)
    for z in range(A.shape[0]):
        if not bd[z].any(): continue
        d=ndi.distance_transform_edt(~bd[z])
        near[z]=(d>=2)&(d<=6)
    ref=em[(A|B)&near&valid]
    if len(ref)<10: return None
    bv=em[bd]; r=ref.mean()
    return dict(nb=int(bd.sum()), f2=float(bv.mean()/r), f4=float((bv<0.7*r).mean()), med=float(np.median(bv)/np.median(ref)),
                f1=float(bv.mean()/em[(A|B)&valid].mean()))
def iface(w,a,b,c,h=(1000,1000,400)):
    c=np.asarray(c,float); h=np.asarray(h,float); box=[(c-h).tolist(),(c+h).tolist()]
    sv=w.segmentation(box,(16,16,40)); seg=sv.data_zyx
    em16=w.em(box,(16,16,40)).data_zyx.astype(float)
    em8=w.em(box,(8,8,40)).data_zyx.astype(float)
    seg8=np.repeat(np.repeat(seg,2,axis=1),2,axis=2)[:, :em8.shape[1], :em8.shape[2]]
    em8=em8[:, :seg8.shape[1], :seg8.shape[2]]
    out={}
    r=feats(seg,em16,a,b); out['s16']=r
    r=feats(seg8,em8,a,b); out['s8']=r
    return out
def task(tid):
    s=json.load(open(f'/work/tasks/{tid}.json')); w=WorldClient(token=toks[tid])
    a,b=[int(x) for x in s['neuroglancer']['layers'][1]['segments']]
    va,vb=geom.mesh_vertices(w,a),geom.mesh_vertices(w,b)
    cl=geom.contacts(va,vb)
    out=[]
    for c in cl[:10]:
        try: r=iface(w,a,b,c['center'])
        except Exception as e: r=str(e)
        out.append((c['n'],c['center'].tolist(),r))
    return tid,len(cl),out
if __name__=='__main__':
    kind=sys.argv[1]
    tids=sorted(t for t,k in labels.items() if k==kind)
    res=[]
    with ThreadPoolExecutor(12) as ex:
        for r in ex.map(task,tids): res.append(r)
    json.dump(res,open(f'/work/.tmp/iface2_{kind}.json','w'),default=float)
