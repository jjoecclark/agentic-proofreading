import numpy as np
from PIL import Image
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from scipy.spatial import cKDTree
import io
def render_local(v, f, p, side_fn=None, half=4000, px=360, mark=True):
    p=np.asarray(p,float); lo=p-half; hi=p+half
    keep=np.all((v>=lo-500)&(v<=hi+500),axis=1)
    fm=f[keep[f].all(1)]
    tri=v[fm]
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9
    cen=tri.mean(1)
    base=np.array([[0.75,0.75,0.75]]*len(tri))
    if side_fn is not None:
        s=side_fn(cen); base[s==1]=[0.95,0.35,0.3]; base[s==2]=[0.3,0.5,0.95]
    fig,axs=plt.subplots(1,3,figsize=(3*px/100,px/100),dpi=100)
    for ax,(a,b,c,name) in zip(axs,[(0,1,2,'x-y (top)'),(0,2,1,'x-z'),(1,2,0,'y-z')]):
        light=np.abs(n[:,c])*0.6+0.4
        order=np.argsort(cen[:,c]) # painter
        cols=np.clip(base*light[:,None],0,1)
        pc=PolyCollection(tri[order][:,:,[a,b]],facecolors=cols[order],edgecolors='none')
        ax.add_collection(pc); ax.set_xlim(lo[a],hi[a]); ax.set_ylim(hi[b],lo[b]) if a==0 and b==1 else ax.set_ylim(lo[b],hi[b])
        if mark: ax.plot(p[a],p[b],'+',color='lime',ms=14,mew=2)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(name,fontsize=8)
    plt.tight_layout(pad=0.2)
    buf=io.BytesIO(); fig.savefig(buf,format='png'); plt.close(fig); buf.seek(0)
    return Image.open(buf).convert('RGB')
def arc_side_fn(fine, s, gap=400.0):
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(fine,axis=0),axis=1))]
    tr=cKDTree(fine)
    def fn(x):
        d,k=tr.query(x); a=arc[k]; o=np.zeros(len(x),np.int8)
        o[(a<s-gap)&(d<2500)]=1; o[(a>s+gap)&(d<2500)]=2; return o
    return fn
