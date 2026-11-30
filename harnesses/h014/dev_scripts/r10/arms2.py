import sys, numpy as np
sys.path.insert(0,'/work/dev')
from arms import *
for t,mode in [('t_0df0b3e5','b'),('t_93c3dd16','b'),('t_e480ed69','b'),('t_a68669f5','m'),('t_fac071b2','m')]:
    d=load(t); W=window(d); v=d['v']; tv=cKDTree(v)
    fine=W['fine']; arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(fine,axis=0),axis=1))]
    c=W['c']
    if mode=='m':
        lo=np.minimum(np.minimum(W['ma'],W['mb']),c-20000)-3000; hi=np.maximum(np.maximum(W['ma'],W['mb']),c+20000)+3000
        P=splitwin.mesh_mincut(v,d['f'],W['ma'],W['mb'],lo,hi)[0]
    else: P=c
    lab,_=splitwin.resample(fine,1000.0)
    sp=arc[np.argmin(np.linalg.norm(fine-P,axis=1))]; sb=arc[np.argmin(np.linalg.norm(fine-c,axis=1))]
    print(t,mode,'len',round(arc[-1]),'bridge',round(sb),'true~',round(sp), list(np.round(P)))
    print(' '.join(f"{i}:{arms(v,tv,q)}/{width(v,tv,q)}" for i,q in enumerate(lab)),flush=True)
