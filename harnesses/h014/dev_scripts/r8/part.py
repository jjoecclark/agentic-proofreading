import sys,numpy as np,networkx as nx,pickle
sys.path.insert(0,'/work/harness')
import soma, splitllm as S
from scipy.spatial import cKDTree
from PIL import Image
R=pickle.load(open('blobs.pkl','rb'))
def load(t):
    d=np.load(f'/work/.tmp/c/{t}.npz'); pos=d['pos']; ids=[int(x) for x in d['l2']]; ix={n:i for i,n in enumerate(ids)}
    G=nx.Graph(); G.add_nodes_from(range(len(ids)))
    for a,b in d['edges']: i,j=ix[int(a)],ix[int(b)]; G.add_edge(i,j,w=float(np.linalg.norm(pos[i]-pos[j]))+1)
    return d,G,pos
def render(t,arcs,out):
    d,G,pos=load(t); blobs=R[t]; A=blobs[0]; B=[b for b in blobs[1:] if np.linalg.norm(b['p']-A['p'])>=8000][0]
    path=soma.soma_path(G,pos,A['p'],B['p']); P=pos[path]; arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
    v=d['v'].astype(float); f=d['f'].astype(np.int64); lo,hi=v.min(0),v.max(0)
    pts,n,_=S.surface_samples(v,f,lo,hi,step_nm=max((hi-lo).max()/1500,100))
    near=cKDTree(pos).query(pts)[1]
    rows=[]
    for a in arcs:
        k=int(np.argmin(np.abs(arc-a*1000)))
        H=G.copy(); H.remove_edge(path[k],path[k+1]); sa=nx.node_connected_component(H,path[0])
        col=np.where(np.isin(near,list(sa))[:,None],[[230,40,40]],[[40,90,230]])
        ims=[S.shaded_image(pts,n,ax,lo,hi,size=600,base=col,marks=[(P[k],str(a),(0,160,0))]) for ax in ((0,1),(0,2))]
        W=Image.new('RGB',(1200,600),'white'); W.paste(ims[0],(0,0)); W.paste(ims[1],(600,0)); rows.append(W)
    M=Image.new('RGB',(1200,600*len(rows))); [M.paste(r,(0,600*i)) for i,r in enumerate(rows)]; M.save(out)
if __name__=='__main__':
    render(sys.argv[1],[float(x) for x in sys.argv[2:]],f'part_{sys.argv[1]}.png')
