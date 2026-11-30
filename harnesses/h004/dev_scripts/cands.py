import json, sys, numpy as np, os
sys.path.insert(0,'/work'); sys.path.insert(0,'/work/harness')
from world_client import WorldClient
from concurrent.futures import ThreadPoolExecutor
import geom, iface
toks=json.load(open('/work/world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def f(tid):
    s=json.load(open(f'/work/tasks/{tid}.json')); w=WorldClient(token=toks[tid])
    segs=s['neuroglancer']['layers'][1]['segments']
    d=np.load(f'/work/.tmp/mesh/{tid}.npz'); va,vb=d['v0'].astype(float),d['v1'].astype(float)
    cl=geom.contacts(va,vb)
    out=[]
    for c in cl[:10]:
        try: r=iface.boundary_ratio(w,int(segs[0]),int(segs[1]),c['center'])
        except Exception as e: r=None
        out.append({'n':c['n'],'center':c['center'].tolist(),'ratio':r})
    return tid,out
tids=[t for t,k in labels.items() if k in ('merge','no_merge')]
res={}
with ThreadPoolExecutor(16) as ex:
    for tid,out in ex.map(f,tids): res[tid]=out
json.dump(res,open('/work/.tmp/cands.json','w'))
