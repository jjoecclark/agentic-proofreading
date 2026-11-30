import numpy as np, collections, json
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
O=np.array([81600,23040,640.]); C=np.array([4096,4096,20480.])
def far_edges(d, tol=np.array([100,100,100.])):
    ids=d['ids0']; e=d['edges0']; pos=d['pos0']; ap=d['ap0']
    idx={int(x):i for i,x in enumerate(ids)}
    lo=np.floor((pos-tol-O)/C).astype(int); hi=np.floor((pos+tol-O)/C).astype(int)
    a=np.array([idx[int(x)] for x in e[:,0]]); b=np.array([idx[int(x)] for x in e[:,1]])
    # min possible per-axis chunk gap
    gap=np.maximum(0,np.maximum(lo[a]-hi[b],lo[b]-hi[a]))
    ok=~(ap[a]|ap[b])
    far=ok&(gap.sum(1)>=1)&((gap>0).sum(1)>=2) | ok&(gap.max(1)>=2)
    return a[far],b[far],pos
out={}
res=collections.defaultdict(list)
for t,k in labels.items():
    if k not in('split','no_split'): continue
    d=np.load(f'/work/.tmp/l2/{t}.npz'); a,b,pos=far_edges(d)
    res[k].append(len(a)); out[t]=[(pos[i].tolist(),pos[j].tolist()) for i,j in zip(a,b)]
for k,v in res.items(): print(k, collections.Counter(v))
json.dump(out,open('/work/.tmp/faredges.json','w'))
