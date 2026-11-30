import sys, numpy as np
sys.path.insert(0,'/work/harness/dev_scripts/r9')
from setup import *
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
import splitwin
def arms(v, tv, p, r0=1500, r1=2500, link=300, minn=20):
    idx = tv.query_ball_point(p, r1)
    if not idx: return 0
    q = v[idx]; dd = np.linalg.norm(q-p,axis=1); q = q[dd>=r0]
    if len(q)<minn: return 0
    pr = cKDTree(q).query_pairs(link, output_type='ndarray')
    M = coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(len(q),len(q)))
    k, lab = connected_components(M, directed=False)
    cnt = np.bincount(lab)
    return int((cnt>=minn).sum())
def width(v, tv, p, r=600):
    return len(tv.query_ball_point(p, r))
if __name__=='__main__':
    t=sys.argv[1]; P=np.array([float(x) for x in sys.argv[2:5]]) if len(sys.argv)>4 else None
    d=load(t); W=window(d); v=d['v']; tv=cKDTree(v)
    fine=W['fine']; arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(fine,axis=0),axis=1))]
    lab, a2 = splitwin.resample(fine, 1000.0)
    sb=arc[np.argmin(np.linalg.norm(fine-W['c'],axis=1))]
    sp = arc[np.argmin(np.linalg.norm(fine-P,axis=1))] if P is not None else -1
    print(t, 'len',round(arc[-1]),'bridge at',round(sb),'true at',round(sp), 'dist P-path', None if P is None else round(np.min(np.linalg.norm(fine-P,axis=1))))
    print(' '.join(f"{i}:{arms(v,tv,q)}/{width(v,tv,q)}" for i,q in enumerate(lab)))
