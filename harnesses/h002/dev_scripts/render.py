import json, sys, numpy as np
sys.path.insert(0,'/work')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from world_client import WorldClient
toks=json.load(open('/work/world_tokens.json'))
for tid in sys.argv[1:]:
    s=json.load(open(f'/work/tasks/{tid}.json'))
    w=WorldClient(token=toks[tid])
    r=int(s['neuroglancer']['layers'][1]['segments'][0])
    g=w.l2_graph(r); pos,ap=w.l2_positions(g.l2_ids)
    idx={int(x):i for i,x in enumerate(g.l2_ids)}
    fig,ax=plt.subplots(1,2,figsize=(14,7))
    for k,(i,j) in enumerate([(0,1),(0,2)]):
        for e in g.edges:
            p=pos[[idx[int(e[0])],idx[int(e[1])]]]
            ax[k].plot(p[:,i]/1000,p[:,j]/1000,'k-',lw=0.5)
        ax[k].scatter(pos[:,i]/1000,pos[:,j]/1000,s=3)
        ax[k].set_aspect('equal'); 
    ax[0].invert_yaxis()
    fig.suptitle(tid); fig.savefig(f'/work/.tmp/{tid}.png',dpi=70); plt.close(fig)
