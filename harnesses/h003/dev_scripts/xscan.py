import sys; sys.path.insert(0,'/work/.tmp')
from arms import *
from concurrent.futures import ProcessPoolExecutor
def scan(tid, r1=1500, r2=2500, minv=40):
    V,A=load(tid); tree=cKDTree(V)
    g=np.unique(np.round(V/1000).astype(int),axis=0)*1000.0
    _,ii=tree.query(g); C=V[np.unique(ii)]
    xs=[]
    for c in C:
        a=arms(V,A,tree,c,r1,r2,minv)
        if len(a)!=4: continue
        dirs=np.array([p-c for n,p in a]); dirs/=np.linalg.norm(dirs,axis=1)[:,None]
        cos=dirs@dirs.T
        # find perfect matching into 2 collinear pairs
        best=min([cos[0,1]+cos[2,3],cos[0,2]+cos[1,3],cos[0,3]+cos[1,2]])
        if best< -1.6: xs.append(c)
    return tid,len(C),len(xs)
labels=[l.split() for l in open('/work/harness/data/train_labels.txt')]
sp=[t for t,k in labels if k=='split'][:20]; ns=[t for t,k in labels if k=='no_split'][:20]
with ProcessPoolExecutor(16) as ex:
    for k,ts in [('split',sp),('no_split',ns)]:
        res=list(ex.map(scan,ts)); print(k,[(r[1],r[2]) for r in res])
