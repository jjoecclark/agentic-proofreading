import numpy as np, glob, os
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
res={'split':[], 'no_split':[]}
for f in glob.glob('/work/.tmp/l2/*_thick.npy'):
    tid=os.path.basename(f)[:10]; th=np.load(f); pos=np.load(f'/work/.tmp/l2/{tid}.npz')['pos0']
    for T in (1500,2000,2500):
        m=th>T
        if m.sum()==0: nc=0
        else:
            P=pos[m]; t=cKDTree(P); pr=t.query_pairs(15000,output_type='ndarray')
            from scipy.sparse import coo_matrix
            n=len(P); M=coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(n,n))
            nc=connected_components(M,directed=False)[0]
        if T==2000: res[labels[tid]].append((nc, round(th.max()), len(th)))
for k,v in res.items():
    import collections
    print(k, sorted(collections.Counter(min(x[0],4) for x in v).items()))
    print('  maxthick pct', np.percentile([x[1] for x in v],[10,25,50,75,90]))
