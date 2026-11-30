import numpy as np, collections
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
O=np.array([81600,23040,640.]); C=np.array([4096,4096,20480.])
res=collections.defaultdict(list)
for t,k in labels.items():
    if k not in('split','no_split'): continue
    d=np.load(f'/work/.tmp/l2/{t}.npz')
    ids=d['ids0']; e=d['edges0']; pos=d['pos0']; ap=d['ap0']
    idx={int(x):i for i,x in enumerate(ids)}
    ch=np.floor((pos-O)/C).astype(int)
    a=np.array([idx[int(x)] for x in e[:,0]]); b=np.array([idx[int(x)] for x in e[:,1]])
    dc=np.abs(ch[a]-ch[b]); l1=dc.sum(1)
    ok=~(ap[a]|ap[b])
    same=((l1==0)&ok).sum(); far=((l1>1)&ok).sum()
    dist=np.linalg.norm(pos[a]-pos[b],axis=1)
    res[k].append((len(ids),same,far,(dist>8000).sum()))
for k,v in res.items():
    v=np.array(v); print(k, 'n',len(v),'frac with same',(v[:,1]>0).mean(),'frac far',(v[:,2]>0).mean(), 'median far',np.median(v[:,2]), 'dist>8um', (v[:,3]>0).mean())
