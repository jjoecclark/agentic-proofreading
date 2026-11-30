import sys,numpy as np,networkx as nx
sys.path.insert(0,'/work/harness'); sys.path.insert(0,'/work/.tmp/dev')
import splitllm as S
from xc import graph
from chain import bridge_sizes
from scipy.spatial import cKDTree
from PIL import Image
def bb(t):
    G,pos,d=graph(t); H=G.subgraph(max(nx.connected_components(G),key=len)).copy()
    bs,n=bridge_sizes(H,next(iter(H.nodes))); (u,v),s=max(bs.items(),key=lambda kv:min(kv[1],n-kv[1]))
    return G,H,pos,d,u,v
if __name__=='__main__':
    t=sys.argv[1]; G,H,pos,d,u,v=bb(t)
    c=(pos[u]+pos[v])/2
    H2=H.copy(); H2.remove_edge(u,v); sa=nx.node_connected_component(H2,u)
    vv=d['v'].astype(float); f=d['f'].astype(np.int64); h=float(sys.argv[2]) if len(sys.argv)>2 else 20000
    pts,n,_=S.surface_samples(vv,f,c-h,c+h,step_nm=40)
    near=cKDTree(pos).query(pts)[1]; isA=np.isin(near,list(sa))
    col=np.where(isA[:,None],[[225,35,35]],[[35,85,225]])
    ims=[S.shaded_image(pts,n,ax,c-h,c+h,size=700,base=col,marks=[(c,'',(0,160,0))]) for ax in ((0,1),(0,2),(1,2))]
    W=Image.new('RGB',(2100,700)); [W.paste(im,(700*i,0)) for i,im in enumerate(ims)]; W.save(f'win2_{t}.png')
    print(t,c.round())
