import sys,numpy as np,networkx as nx,pickle
sys.path.insert(0,'/work/harness'); sys.path.insert(0,'/work/.tmp/dev')
import soma, splitllm as S
from part import load, R
from scipy.spatial import cKDTree
from PIL import Image
def setup(t):
    d,G,pos=load(t); blobs=R[t]; A=blobs[0]; B=[b for b in blobs[1:] if np.linalg.norm(b['p']-A['p'])>=8000][0]
    path=soma.soma_path(G,pos,A['p'],B['p']); soma.pick_junction.G=G
    j=soma.pick_junction(path,pos,A['p'],B['p'],'bridge'); P=pos[path]
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
    return d,G,pos,path,j,P,arc
def at(P,arc,s):
    s=float(np.clip(s,0,arc[-1])); k=int(np.clip(np.searchsorted(arc,s)-1,0,len(arc)-2)); f=(s-arc[k])/max(arc[k+1]-arc[k],1e-9)
    return P[k]+f*(P[k+1]-P[k])
if __name__=='__main__':
    t=sys.argv[1]; d,G,pos,path,j,P,arc=setup(t)
    c0=(arc[j]+arc[j+1])/2; c=at(P,arc,c0)
    H=G.copy(); H.remove_edge(path[j],path[j+1]); sa=nx.node_connected_component(H,path[0])
    v=d['v'].astype(float); f=d['f'].astype(np.int64); h=20000
    pts,n,_=S.surface_samples(v,f,c-h,c+h,step_nm=40)
    near=cKDTree(pos).query(pts)[1]; isA=np.isin(near,list(sa))
    col=np.where(isA[:,None],[[225,35,35]],[[35,85,225]])
    labs=[(at(P,arc,c0+o*1000),f"{o:+d}",(0,140,0)) for o in range(-15,16,5)]
    ims=[S.shaded_image(pts,n,ax,c-h,c+h,size=800,base=col,labels=labs) for ax in ((0,1),(0,2),(1,2))]
    W=Image.new('RGB',(2400,800)); [W.paste(im,(800*i,0)) for i,im in enumerate(ims)]; W.save(f'win_{t}.png')
    print(t,c.round(),arc[j],len(path))
