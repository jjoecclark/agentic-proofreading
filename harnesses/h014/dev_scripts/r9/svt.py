import sys,time,json,numpy as np
from setup import *
t=sys.argv[1]; d=load(t); W=window(d); w=WorldClient(token=toks[t])
p=W['c']; h=np.array([2000,2000,1000.])
t0=time.time(); sv=w.supervoxels([(p-h).tolist(),(p+h).tolist()],(16,16,40)); t1=time.time()
em=sv; t2=time.time()
u=np.unique(sv.data_zyx); r=w.roots(u[u!=0]); t3=time.time()
em8=w.em([(p-h).tolist(),(p+h).tolist()],(8,8,40)); t4=time.time()
print(sv.data_zyx.shape, em.data_zyx.shape, len(u), t1-t0,t2-t1,t3-t2,t4-t3, (np.asarray(r)==np.uint64(int(d['root']))).sum())
