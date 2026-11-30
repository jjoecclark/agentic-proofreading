import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
k=sys.argv[1]; tids=[t for t,v in sorted(labels.items()) if v==k][int(sys.argv[2]):int(sys.argv[3])]
fig,axs=plt.subplots(len(tids)//4+(len(tids)%4>0),4,figsize=(20,5*(len(tids)//4+1)))
for ax,t in zip(axs.flat,tids):
    d=np.load(f'/work/.tmp/l2/{t}.npz'); p=d['pos0']/1000; ids=d['ids0']; e=d['edges0']
    idx={int(x):i for i,x in enumerate(ids)}
    for a,b in e:
        i,j=idx[int(a)],idx[int(b)]; ax.plot([p[i,0],p[j,0]],[p[i,1],p[j,1]],'k-',lw=.5)
    ax.set_title(f'{t} n={len(ids)}'); ax.invert_yaxis(); ax.set_aspect('equal')
plt.savefig(f'/work/.tmp/view_{k}_{sys.argv[2]}.png',dpi=50)
