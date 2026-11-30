import json, sys, numpy as np, os, pickle
sys.path.insert(0,'/work')
from world_client import WorldClient
from concurrent.futures import ThreadPoolExecutor
toks=json.load(open('/work/world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def face(w,a,b,c,h=(1000,1000,600)):
    c=np.asarray(c,float); h=np.asarray(h,float)
    vol=w.segmentation([(c-h).tolist(),(c+h).tolist()],(16,16,40)); v=vol.data_zyx
    A=v==np.uint64(a); B=v==np.uint64(b)
    za=np.nonzero(A.any((1,2)))[0]; zb=np.nonzero(B.any((1,2)))[0]
    if za.max()<zb.min(): lo,hi,fl,fh=za.max(),zb.min(),A,B
    elif zb.max()<za.min(): lo,hi,fl,fh=zb.max(),za.min(),B,A
    else: return None
    m1=fl[lo]; m2=fh[hi]
    iou=(m1&m2).sum()/max(1,(m1|m2).sum())
    c1=np.argwhere(m1).mean(0)*16; c2=np.argwhere(m2).mean(0)*16
    # empty segmentation slices between
    gapz=hi-lo-1
    blank=[float((v[z]==0).mean()) for z in range(lo+1,hi)]
    em=w.em([(c-h).tolist(),(c+h).tolist()],(16,16,40)).data_zyx
    emstd=[float(em[z].std()) for z in range(max(0,lo-1),min(len(em),hi+2))]
    emmean=[float(em[z].mean()) for z in range(max(0,lo-1),min(len(em),hi+2))]
    return dict(iou=float(iou),a1=int(m1.sum()),a2=int(m2.sum()),off=float(np.linalg.norm(c1-c2)),gapz=int(gapz),blank=blank,emstd=emstd,emmean=emmean,lo=int(lo),nz=len(v))
def f(t):
    d=pickle.load(open(f'/work/.tmp/zsep/{t}.pkl','rb'))
    s=json.load(open(f'/work/tasks/{t}.json')); w=WorldClient(token=toks[t])
    a,b=[int(x) for x in s['neuroglancer']['layers'][1]['segments']]
    out=[]
    for c in d['cl']:
        if c['z'] and c['z']['nboth']==0:
            out.append((c['n'],face(w,a,b,c['center'])))
    return t,out
tids=[t for t,k in labels.items() if k in ('merge','no_merge')]
tids=[t for t in tids if any(c['z'] and c['z']['nboth']==0 for c in pickle.load(open(f'/work/.tmp/zsep/{t}.pkl','rb'))['cl'])]
with ThreadPoolExecutor(24) as ex: res=list(ex.map(f,tids))
pickle.dump(res,open('/work/.tmp/face.pkl','wb'))
for t,out in res:
    for n,fc in out:
        print(labels[t][:4],t,n,{k:(round(v,2) if isinstance(v,float) else v) for k,v in fc.items() if k not in('blank','emstd','emmean')}, 'blank',[round(x,2) for x in fc['blank']],'emstd',[round(x) for x in fc['emstd']])
