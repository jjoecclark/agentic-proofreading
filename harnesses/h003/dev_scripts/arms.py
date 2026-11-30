import numpy as np, sys, time
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components

def load(tid):
    d=np.load(f'/work/.tmp/mesh/{tid}.npz'); v=d['v'].astype(np.float64); f=d['f']
    q=np.round(v/8).astype(np.int64)
    u,inv=np.unique(q,axis=0,return_inverse=True); inv=inv.ravel()
    V=np.zeros((len(u),3)); np.add.at(V,inv,v); V/=np.bincount(inv,minlength=len(u))[:,None]
    F=inv[f]
    e=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); e=e[e[:,0]!=e[:,1]]
    n=len(V); A=coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(n,n)).tocsr(); A=A+A.T
    return V,A

def arms(V,A,tree,c,r1=1500,r2=2500,minv=10):
    idx=np.array(tree.query_ball_point(c,r2))
    if len(idx)<20: return []
    sub=A[idx][:,idx]
    k,lab=connected_components(sub,directed=False)
    d=np.linalg.norm(V[idx]-c,axis=1)
    lc=lab[np.argmin(d)]
    m=(lab==lc)
    sh=m&(d>r1)
    si=np.where(sh)[0]
    if len(si)==0: return []
    k2,l2=connected_components(sub[si][:,si],directed=False)
    out=[]
    for j in range(k2):
        p=V[idx[si[l2==j]]]
        if len(p)>=minv: out.append((len(p),p.mean(0)))
    return out
