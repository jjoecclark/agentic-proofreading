import json,sys,numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, glob
t=sys.argv[1]
v=np.load(glob.glob(f'/work/.tmp/mesh/{t}_*.npy')[0])
d=json.load(open(f'/work/.tmp/soma/{t}.json'))
c=[x for x in d['c'] if x[2]>=1200]
v=v[np.random.default_rng(0).choice(len(v),min(len(v),150000),replace=False)]
fig,ax=plt.subplots(1,2,figsize=(16,8))
for a,(i,j) in zip(ax,[(0,1),(0,2)]):
    a.scatter(v[:,i]/1000,v[:,j]/1000,s=0.1,c='k',alpha=0.2)
    for k,x in enumerate(c): a.scatter(x[0][i]/1000,x[0][j]/1000,s=200,facecolors='none',edgecolors='r'); a.text(x[0][i]/1000,x[0][j]/1000,f'{k}:{x[2]:.0f}',color='r')
    a.set_aspect('equal'); a.invert_yaxis()
plt.savefig(f'/work/.tmp/s/{t}.png',dpi=70)
