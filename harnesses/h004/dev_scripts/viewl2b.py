import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
tids=sys.argv[2:]
fig,axs=plt.subplots(len(tids),3,figsize=(30,10*len(tids)))
for row,t in zip(np.atleast_2d(axs),tids):
    d=np.load(f'/work/.tmp/l2/{t}.npz'); p=d['pos0']/1000; ids=d['ids0']; e=d['edges0']
    idx={int(x):i for i,x in enumerate(ids)}
    a=np.array([idx[int(x)] for x in e[:,0]]); b=np.array([idx[int(x)] for x in e[:,1]])
    for ax,(i,j) in zip(row,[(0,1),(0,2),(2,1)]):
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection(np.stack([p[a][:,[i,j]],p[b][:,[i,j]]],1),colors='k',lw=.6))
        ax.autoscale(); ax.set_aspect('equal'); ax.grid(True)
        if j==1: ax.invert_yaxis()
    row[0].set_title(f'{t} n={len(ids)}',fontsize=30)
plt.tight_layout(); plt.savefig(sys.argv[1],dpi=30)
