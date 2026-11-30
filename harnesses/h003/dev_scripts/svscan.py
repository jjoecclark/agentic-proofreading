import json, sys, numpy as np
sys.path.insert(0,'/work')
from world_client import WorldClient
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
toks=json.load(open('/work/world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def box_pairs(w,r,c,h=(1000,1000,400),minb=20):
    c=np.asarray(c,float); h=np.asarray(h,float); box=[(c-h).tolist(),(c+h).tolist()]
    sv=w.supervoxels(box,(16,16,40)).data_zyx
    em=w.em(box,(16,16,40)).data_zyx.astype(float)
    u=np.unique(sv); u=u[u!=0]
    ro=w.roots(u); keep=u[ro==np.uint64(r)]
    M=np.isin(sv,keep)&(em>0)
    res=[]
    pairs={}
    for ax in (1,2):
        a=sv; b=np.roll(sv,1,axis=ax); mb=np.roll(M,1,axis=ax)
        m=M&mb&(a!=b)
        if ax==1: m[:,0,:]=False
        else: m[:,:,0]=False
        za,ya,xa=np.nonzero(m)
        A=a[m]; B=b[m]
        lo=np.minimum(A,B); hi=np.maximum(A,B)
        for k,(p,q) in enumerate(zip(lo,hi)):
            pairs.setdefault((int(p),int(q)),[]).append(em[za[k],ya[k],xa[k]])
    if not pairs: return []
    ref=np.median(em[M])
    for k,v in pairs.items():
        if len(v)>=minb: res.append((k,len(v),float(np.mean(v)/ref)))
    return res
def task(tid,nbox=12):
    s=json.load(open(f'/work/tasks/{tid}.json')); w=WorldClient(token=toks[tid])
    r=int(s['neuroglancer']['layers'][1]['segments'][0])
    d=np.load(f'/work/.tmp/l2/{tid}.npz'); pos=d['pos0']; ap=d['ap0']
    rng=np.random.default_rng(0); idx=rng.choice(np.where(~ap)[0],nbox,replace=False)
    out=[]
    for i in idx:
        try: out+= [x[2] for x in box_pairs(w,r,pos[i])]
        except Exception as e: print(e)
    return tid,out
if __name__=='__main__':
    for kind in ['no_split','split']:
        tids=sorted(t for t,k in labels.items() if k==kind)[:6]
        with ThreadPoolExecutor(6) as ex:
            for tid,o in ex.map(task,tids):
                o=np.array(o); print(kind,tid,len(o),np.percentile(o,[1,5,50]).round(2) if len(o) else '', (o<0.8).sum(),flush=True)
