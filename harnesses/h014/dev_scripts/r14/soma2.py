import json,sys
from common import *
sys.path.insert(0,'/work/harness/dev_scripts/r13'); from feat import graph
import networkx as nx
from scipy.spatial import cKDTree
for t in "t_3e4ba717 t_4bac8d5d t_7b919fc3 t_9d3d9f71 t_b69f558e t_b8300b29 t_e881d563 t_ef9fbc0a".split():
    info=json.loads(json.load(open(f'/work/feedback/train/{t}/decision.json'))['notes'])
    bl=info['blobs']; A=np.array(bl[0][1:]); B=[np.array(b[1:]) for b in bl[1:] if np.linalg.norm(np.array(b[1:])-A)>=8000][0]
    d=load(t); G=graph(d); pos=d['pos']; kd=cKDTree(pos)
    w=dict(); 
    for u,v in G.edges: G[u][v]['w']=float(np.linalg.norm(pos[u]-pos[v]))
    pa=kd.query(A)[1]; pb=kd.query(B)[1]; path=nx.shortest_path(G,pa,pb,weight='w')
    P=pos[path]; arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
    c=np.array(GT[t]['c']); k=np.argmin(np.linalg.norm(P-c,axis=1)); off=np.linalg.norm(P[k]-c)
    # distance of GT to each soma straight line
    print(t,len(pos),'r',bl[0][0],[b[0] for b in bl[1:]],'L=%.0f'%(arc[-1]/1000),'gt_frac=%.2f'%(arc[k]/arc[-1]),'off=%.1f'%(off/1000),'dA=%.0f dB=%.0f'%(np.linalg.norm(c-A)/1000,np.linalg.norm(c-B)/1000), GT[t]['verified'])
print('---crossings')
for t in "t_3e4ba717 t_4bac8d5d t_7b919fc3 t_9d3d9f71 t_b69f558e t_b8300b29 t_e881d563 t_ef9fbc0a".split():
    info=json.loads(json.load(open(f'/work/feedback/train/{t}/decision.json'))['notes'])
    bl=info['blobs']; A=np.array(bl[0][1:]); B=[np.array(b[1:]) for b in bl[1:] if np.linalg.norm(np.array(b[1:])-A)>=8000][0]
    d=load(t); G=graph(d); pos=d['pos']; kd=cKDTree(pos)
    for u,v in G.edges: G[u][v]['w']=float(np.linalg.norm(pos[u]-pos[v]))
    path=nx.shortest_path(G,kd.query(A)[1],kd.query(B)[1],weight='w'); P=pos[path]
    f=np.linalg.norm(P-A,axis=1)-np.linalg.norm(P-B,axis=1)
    xs=[]
    for i in range(len(P)-1):
        if f[i]==0 or f[i]*f[i+1]<0:
            s=f[i]/(f[i]-f[i+1]); xs.append(P[i]+s*(P[i+1]-P[i]))
    c=np.array(GT[t]['c'])
    # GT also: geodesic midpoint
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; mid=P[np.argmin(np.abs(arc-arc[-1]/2))]
    print(t,len(xs),[round(np.linalg.norm(x-c)/1000,1) for x in xs],'geomid',round(np.linalg.norm(mid-c)/1000,1))
