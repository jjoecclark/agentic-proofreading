import json,sys,numpy as np,networkx as nx
sys.path.insert(0,'/work'); sys.path.insert(0,'/work/harness')
from world_client import WorldClient
import soma
tok=json.load(open('/work/world_tokens.json'))
R='/probe/results/055929_939458'
for t in sys.argv[1:]:
    info=json.loads(json.load(open(f'{R}/{t}/decision.json'))['notes'])
    st=json.load(open(f'/work/tasks/{t}.json'))
    r=int([s for l in st['neuroglancer']['layers'] if l['type']=='segmentation' for s in l['segments']][0])
    w=WorldClient(token=tok[t])
    G,pos=soma.l2_nx(w,r)
    A=np.array(info['blobs'][0][1:],float); B=np.array(info['blobs'][1][1:],float)
    path=soma.soma_path(G,pos,A,B)
    P=pos[path]; arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
    H=G.subgraph(max(nx.connected_components(G),key=len)); n=H.number_of_nodes()
    br=set(nx.bridges(H)); out=[]
    for k in range(len(path)-1):
        u,v=path[k],path[k+1]
        if (u,v) in br or (v,u) in br:
            H2=H.copy(); H2.remove_edge(u,v); s=len(nx.node_connected_component(H2,u))
            out.append((k,round(arc[k]/1000),s,n-s))
    print(t,n,len(path),round(arc[-1]/1000),len(out)); print('  ',out)
