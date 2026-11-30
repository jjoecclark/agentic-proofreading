import sys, numpy as np
sys.path.insert(0,'/work/harness/dev_scripts/r9')
from setup import *
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
t=sys.argv[1]; p=np.array([float(x) for x in sys.argv[2:5]]); out=sys.argv[5]
d=load(t); v=d['v']; 
fig,ax=plt.subplots(1,3,figsize=(15,5))
for i,(a,b) in enumerate([(0,1),(0,2),(1,2)]):
    for R,c,s in [(20000,'0.6',0.3),]:
        m=np.all(np.abs(v-p)<R,axis=1)
        ax[i].scatter(v[m,a],v[m,b],s=s,c=c)
    ax[i].plot(p[a],p[b],'r+',ms=20,mew=2); ax[i].set_aspect('equal'); ax[i].invert_yaxis() if b==1 else None
plt.savefig(out+'_mesh.png',dpi=70); 
w=WorldClient(token=toks[t]); root=np.uint64(int(d['root'])); half=2500
tiles=[]
for dz in (-400,-200,0,200,400):
    c=p+[0,0,dz]; box=[[c[0]-half,c[1]-half,c[2]],[c[0]+half,c[1]+half,c[2]+40]]
    E=w.em(box,(8,8,40)).data_zyx[0].astype(float)
    S=w.segmentation(box,(16,16,40)).data_zyx[0]
    m=np.kron((S==root).astype(np.uint8),np.ones((2,2),np.uint8)).astype(bool)[:E.shape[0],:E.shape[1]]
    rgb=np.stack([E,E,E],-1); edge=m&~ndi.binary_erosion(m,iterations=2); rgb[edge]=[255,0,0]
    h,wd=E.shape; rgb[h//2-3:h//2+4,wd//2]=[0,255,0]; rgb[h//2,wd//2-3:wd//2+4]=[0,255,0]
    tiles.append(Image.fromarray(np.clip(rgb,0,255).astype(np.uint8)))
W=Image.new('RGB',(sum(t.width for t in tiles)+10*len(tiles),tiles[0].height),'white'); x=0
for t_ in tiles: W.paste(t_,(x,0)); x+=t_.width+10
W.save(out+'_em.png')
