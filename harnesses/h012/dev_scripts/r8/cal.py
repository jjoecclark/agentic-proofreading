import sys,numpy as np,networkx as nx,pickle
sys.path.insert(0,'/work/harness'); sys.path.insert(0,'/work/.tmp/dev')
import soma
from part import load, R
from scipy.spatial import cKDTree
def radius_at(tv,v,p,r=1500):
    idx=tv.query_ball_point(p,r)
    if len(idx)<20: return np.nan
    X=v[idx]-v[idx].mean(0); w,U=np.linalg.eigh(X.T@X); ax=U[:,-1]
    res=X-np.outer(X@ax,ax); return float(np.median(np.linalg.norm(res,axis=1)))
for t in sys.argv[1:]:
    d,G,pos=load(t); blobs=R[t]; A=blobs[0]; B=[b for b in blobs[1:] if np.linalg.norm(b['p']-A['p'])>=8000][0]
    path=soma.soma_path(G,pos,A['p'],B['p']); P=pos[path]; arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
    v=np.unique(np.round(d['v']).astype(np.int64),axis=0).astype(float); tv=cKDTree(v)
    # snap path to mesh
    rad=[radius_at(tv,v,v[tv.query(p)[1]]) for p in P]
    print(t,' '.join(f"{a/1000:.0f}:{r:.0f}" for a,r in zip(arc,rad)))
