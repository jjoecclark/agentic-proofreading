import numpy as np, io
from PIL import Image
def render(w,a,b,c,half_xy=700,nz=3,zhalf=6):
    c=np.asarray(c,float); h=np.array([half_xy,half_xy,zhalf*40.]); box=[(c-h).tolist(),(c+h).tolist()]
    em=w.em(box,(8,8,40)).data_zyx
    seg=w.segmentation(box,(16,16,40)).data_zyx; seg=np.repeat(np.repeat(seg,2,1),2,2)
    Z=min(em.shape[0],seg.shape[0]); Y=min(em.shape[1],seg.shape[1]); X=min(em.shape[2],seg.shape[2])
    em=em[:Z,:Y,:X]; seg=seg[:Z,:Y,:X]
    A=seg==np.uint64(a); B=seg==np.uint64(b)
    adj=[]
    for z in range(Z):
        n=0
        for ax in (0,1):
            for s in (1,-1): n+=(A[z]&np.roll(B[z],s,ax)).sum()
        adj.append(n if em[z].mean()>5 else -1)
    zs=sorted(np.argsort(adj)[::-1][:nz])
    rows=[]
    for z in zs:
        g=em[z].astype(float)
        rgb=np.stack([g]*3,-1)
        t=rgb.copy(); t[A[z]]=t[A[z]]*0.55+np.array([255,0,0])*0.45; t[B[z]]=t[B[z]]*0.55+np.array([0,90,255])*0.45
        sep=np.full((g.shape[0],6,3),255.)
        rows.append(np.concatenate([rgb,sep,t],1))
        rows.append(np.full((6,rows[-1].shape[1],3),255.))
    img=np.concatenate(rows[:-1],0).clip(0,255).astype(np.uint8)
    im=Image.fromarray(img); im=im.resize((im.width*2,im.height*2),Image.BICUBIC)
    bio=io.BytesIO(); im.save(bio,'PNG'); return bio.getvalue(), [int(adj[z]) for z in zs]
