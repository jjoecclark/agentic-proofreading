import json,time,sys,os
import numpy as np
sys.path.insert(0,'/work')
from world_client import WorldClient
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
tok=json.load(open('/work/world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
os.makedirs('/work/.tmp/mesh',exist_ok=True); os.makedirs('/work/.tmp/soma',exist_ok=True)
def seg_of(t):
    st=json.load(open(f'/work/tasks/{t}.json'))
    return [int(s) for l in st['neuroglancer']['layers'] if l['type']=='segmentation' for s in l['segments']]
def verts(w,t,r):
    f=f'/work/.tmp/mesh/{t}_{r}.npy'
    if os.path.exists(f): return np.load(f)
    v=np.unique(np.asarray(w.mesh(r).vertices_nm_xyz,dtype=np.float32),axis=0); np.save(f,v); return v
def cands(v, vox=400.0, thr=1200.0):
    lo=v.min(0); idx=((v-lo)/vox).astype(int); sh=idx.max(0)+3
    occ=np.zeros(sh[::-1],bool); occ[idx[:,2]+1,idx[:,1]+1,idx[:,0]+1]=True
    occ=ndi.binary_closing(occ,iterations=1)
    fill=np.stack([ndi.binary_fill_holes(s) for s in occ])
    edt=ndi.distance_transform_edt(fill)*vox
    mx=ndi.maximum_filter(edt,size=9)
    pk=np.argwhere((edt==mx)&(edt>=thr))
    val=edt[tuple(pk.T)]
    o=np.argsort(-val); pk=pk[o]; val=val[o]
    pts=(pk[:,::-1]-1+0.5)*vox+lo
    keep=[]
    for p,vv in zip(pts,val):
        if all(np.linalg.norm(p-q[0])>5000 for q in keep): keep.append((p,vv))
        if len(keep)>=25: break
    return keep
def verify(w,r,p,half=4500):
    best=0; 
    for dz in (-400,0,400):
        c=np.array(p)+[0,0,dz]
        vol=w.segmentation([[c[0]-half,c[1]-half,c[2]],[c[0]+half,c[1]+half,c[2]+40]],(16,16,40))
        m=vol.data_zyx[0][::4,::4]==np.uint64(r)
        if not m.any(): continue
        m=ndi.binary_fill_holes(m)
        best=max(best,ndi.distance_transform_edt(m).max()*64)
    return best
def run(t):
    out=f'/work/.tmp/soma/{t}.json'
    if os.path.exists(out): return
    try:
        w=WorldClient(token=tok[t]); r=seg_of(t)[0]
        v=verts(w,t,r); ks=cands(v)
        res=[]
        for p,vv in ks: res.append([p.tolist(),float(vv),float(verify(w,r,p))])
        json.dump({'nv':len(v),'c':res},open(out,'w'))
    except Exception as e: print(t,repr(e))
ts=[t for t,k in labels.items() if k in ('split','no_split')]
ts=sorted(ts,key=lambda t:(labels[t]!='split',t))
if len(sys.argv)>1: ts=ts[:int(sys.argv[1])]
with ThreadPoolExecutor(8) as ex: list(ex.map(run,ts))
