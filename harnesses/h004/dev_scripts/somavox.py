import numpy as np, collections, sys
from scipy import ndimage as ndi
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def somas(v, res=250.0, rmin=1500.0):
    lo=v.min(0)-2*res; idx=np.floor((v-lo)/res).astype(int); sh=idx.max(0)+3
    occ=np.zeros(sh[::-1],bool); occ[idx[:,2],idx[:,1],idx[:,0]]=True
    occ=ndi.binary_closing(occ,iterations=1)
    fill=np.zeros_like(occ)
    for z in range(occ.shape[0]): fill[z]=ndi.binary_fill_holes(occ[z])
    # also fill along x
    fill2=np.zeros_like(occ)
    for x in range(occ.shape[2]): fill2[:,:,x]=ndi.binary_fill_holes(occ[:,:,x])
    fill=fill&fill2 | occ
    edt=ndi.distance_transform_edt(fill,sampling=res)
    core=edt>=rmin
    lab,n=ndi.label(core)
    out=[]
    for i in range(1,n+1):
        zz,yy,xx=np.where(lab==i); k=np.argmax(edt[zz,yy,xx])
        out.append((float(edt[zz[k],yy[k],xx[k]]), (lo+np.array([xx[k],yy[k],zz[k]])*res+res/2).tolist(), len(zz)))
    return sorted(out,reverse=True)
if __name__=='__main__':
    res=collections.defaultdict(list)
    for t,k in sorted(labels.items()):
        if k not in('split','no_split'): continue
        v=np.load(f'/work/.tmp/mesh/{t}.npz')['v0']
        s=somas(v); res[k].append(len(s))
        if k=='split' or len(s)>1: print(t,k,[(round(a),[round(c/1000) for c in b],n) for a,b,n in s[:4]])
    for k,v in res.items(): print(k,collections.Counter(v))
