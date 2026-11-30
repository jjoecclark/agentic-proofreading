import sys,numpy as np
from setup import *
import splitllm as S
from PIL import Image
t=sys.argv[1]; T=np.array([float(x) for x in sys.argv[2:5]]); h=float(sys.argv[5]) if len(sys.argv)>5 else 8000
d=load(t); W=window(d); v=d['v'].astype(float); f=d['f'].astype(np.int64)
fine=W['fine']; arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(fine,axis=0),axis=1))]
c=T
pts,n,_=S.surface_samples(v,f,c-h,c+h,step_nm=max(h/500,20))
def at(s):
    s=float(np.clip(s,0,arc[-1])); k=int(np.clip(np.searchsorted(arc,s)-1,0,len(arc)-2)); q=(s-arc[k])/max(arc[k+1]-arc[k],1e-9); return fine[k]+q*(fine[k+1]-fine[k])
sT=arc[int(np.argmin(np.linalg.norm(fine-T,axis=1)))]
labs=[(at(sT+o*1000),f"{o:+d}",(0,140,0)) for o in range(-8,9,2)]+[(T,"T",(255,0,0)),(W['c'],"B",(0,0,255))]
ims=[S.shaded_image(pts,n,ax,c-h,c+h,size=700,labels=labs) for ax in ((0,1),(0,2),(1,2))]
Wd=Image.new('RGB',(2100,700)); [Wd.paste(im,(700*i,0)) for i,im in enumerate(ims)]; Wd.save(f'/work/.tmp/dev/win_{t}.png')
