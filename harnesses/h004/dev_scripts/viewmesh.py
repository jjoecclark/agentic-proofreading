import numpy as np, sys, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/work'); from world_client import WorldClient
toks=json.load(open('/work/world_tokens.json'))
t=sys.argv[1]; s=json.load(open(f'/work/tasks/{t}.json')); r=int(s['neuroglancer']['layers'][1]['segments'][0])
w=WorldClient(token=toks[t]); m=w.mesh(r); v=m.vertices_nm_xyz/1000
v=v[np.random.default_rng(0).choice(len(v),min(len(v),200000),replace=False)]
fig,axs=plt.subplots(1,3,figsize=(30,10))
for ax,(i,j) in zip(axs,[(0,1),(0,2),(2,1)]):
    ax.scatter(v[:,i],v[:,j],s=.05,c='k'); ax.set_aspect('equal'); ax.invert_yaxis() if j==1 else None; ax.grid(True)
plt.tight_layout(); plt.savefig(f'/work/.tmp/mesh_{t}.png',dpi=40)
