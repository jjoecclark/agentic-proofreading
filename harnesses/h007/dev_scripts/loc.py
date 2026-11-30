import json,sys,numpy as np,networkx as nx, glob, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/work'); sys.path.insert(0,'/work/harness')
from world_client import WorldClient
import soma
tok=json.load(open('/work/world_tokens.json'))
R='/probe/results/055929_939458'
t=sys.argv[1]; rad=float(sys.argv[2]) if len(sys.argv)>2 else 8000
info=json.loads(json.load(open(f'{R}/{t}/decision.json'))['notes'])
st=json.load(open(f'/work/tasks/{t}.json'))
r=int([s for l in st['neuroglancer']['layers'] if l['type']=='segmentation' for s in l['segments']][0])
w=WorldClient(token=tok[t])
G,pos=soma.l2_nx(w,r)
A=np.array(info['blobs'][0][1:],float); B=np.array(info['blobs'][1][1:],float)
path=soma.soma_path(G,pos,A,B); soma.pick_junction.G=G
j=soma.pick_junction(path,pos,A,B,'bridge')
v=np.load(glob.glob(f'/work/.tmp/mesh/{t}_*.npy')[0])
c=(pos[path[j]]+pos[path[j+1]])/2
m=np.abs(v-c).max(1)<rad
vv=v[m]
fig,ax=plt.subplots(1,3,figsize=(21,7))
P=pos[path]
for a,(i,k) in zip(ax,[(0,1),(0,2),(1,2)]):
    a.scatter(vv[:,i]/1000,vv[:,k]/1000,s=0.2,c='k',alpha=0.3)
    sel=np.abs(P-c).max(1)<rad*1.5
    a.plot(P[sel,i]/1000,P[sel,k]/1000,'b.-')
    a.scatter([pos[path[j]][i]/1000],[pos[path[j]][k]/1000],c='r',s=80)
    a.scatter([pos[path[j+1]][i]/1000],[pos[path[j+1]][k]/1000],c='g',s=80)
    a.set_aspect('equal')
plt.savefig(f'/work/.tmp/s/loc_{t}.png',dpi=60)
print(pos[path[j]],pos[path[j+1]])
