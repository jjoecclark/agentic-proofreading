"""Whole-segment supervoxel-contact scan."""
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
TILE=np.array([4000.,4000.,2000.])
def tile_contacts(w, r, lo):
    box=[lo.tolist(),(lo+TILE).tolist()]
    for k in range(3):
        try:
            V=w.supervoxels(box,(16,16,40)); sv=V.data_zyx
            seg=w.segmentation(box,(16,16,40)).data_zyx
            m=seg==np.uint64(r)
            if m.sum()<20: return None
            em=w.em(box,(8,8,40)).data_zyx
            break
        except Exception as e:
            if k==2: return None
            time.sleep(1)
    Z=min(sv.shape[0],em.shape[0]); Y=min(sv.shape[1],em.shape[1]//2); X=min(sv.shape[2],em.shape[2]//2)
    sv=sv[:Z,:Y,:X]; m=m[:Z,:Y,:X]
    e=em[:Z,:2*Y,:2*X].astype(np.float32).reshape(Z,Y,2,X,2)
    zero=(e==0).any((2,4)); e=e.mean((2,4))
    org=np.asarray(V.origin_nm_xyz,float)
    inner=float(np.median(e[m&~zero])) if (m&~zero).any() else 130.0
    recs=[]
    for ax in range(3):
        a=[slice(None)]*3; b=[slice(None)]*3; a[ax]=slice(0,-1); b[ax]=slice(1,None)
        a=tuple(a); b=tuple(b)
        A=sv[a]; B=sv[b]; ok=m[a]&m[b]&(A!=B)
        if not ok.any(): continue
        idx=np.argwhere(ok)
        lo_=np.minimum(A[ok],B[ok]); hi_=np.maximum(A[ok],B[ok])
        dk=np.minimum(e[a][ok],e[b][ok])/inner
        zz=(zero[a][ok]|zero[b][ok])
        recs.append((lo_,hi_,np.full(len(lo_),ax),dk,zz,org+idx[:,::-1]*[16,16,40]))
    if not recs: return None
    lo_,hi_,ax,dk,zz,p=[np.concatenate(x) for x in zip(*recs)]
    return lo_,hi_,ax,dk,zz,p
def scan(w, r, v, workers=12, max_tiles=3000, log=print):
    t0=time.time()
    keys=np.unique(np.floor(v/TILE).astype(np.int64),axis=0)
    if len(keys)>max_tiles: keys=keys[np.random.default_rng(0).choice(len(keys),max_tiles,replace=False)]
    out=[]
    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(lambda k: tile_contacts(w,r,k*TILE), keys):
            if res is not None: out.append(res)
    lo_,hi_,ax,dk,zz,p=[np.concatenate(x) for x in zip(*out)]
    # aggregate per pair
    key=lo_.astype(np.uint64).astype(object)  # slow? use structured
    pair=np.stack([lo_,hi_],1).view([('a',np.uint64),('b',np.uint64)]).ravel()
    u,inv=np.unique(pair,return_inverse=True)
    n=np.bincount(inv); nz=np.bincount(inv,ax==2)
    D=np.bincount(inv,dk)/n; Z=np.bincount(inv,zz)/n
    P=np.stack([np.bincount(inv,p[:,i])/n for i in range(3)],1)
    log(f'scan {len(keys)} tiles {len(u)} contacts {time.time()-t0:.0f}s')
    return {'a':u['a'],'b':u['b'],'n':n,'nz':nz,'dark':D,'zero':Z,'pos':P}
