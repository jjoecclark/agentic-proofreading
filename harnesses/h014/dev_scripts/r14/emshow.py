import sys, pickle
from common import *
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
def panel(t, p, a=None, b=None, half=1200, out='x.png', nz=(-2,-1,0,1,2)):
    w=world(t); r=load(t)['root']; p=np.asarray(p,float)
    ims=[]
    for dz in nz:
        q=p+[0,0,40*dz]; box=[(q-[half,half,20]).tolist(),(q+[half,half,20]).tolist()]
        em=w.em(box,(8,8,40)).data_zyx[0].astype(np.uint8)
        V=w.supervoxels(box,(16,16,40)); sv=V.data_zyx[0]; seg=w.segmentation(box,(16,16,40)).data_zyx[0]
        sv=np.kron(sv,np.ones((2,2),sv.dtype))[:em.shape[0],:em.shape[1]]; seg=np.kron(seg,np.ones((2,2),seg.dtype))[:em.shape[0],:em.shape[1]]
        m=seg==np.uint64(r)
        rgb=np.stack([em]*3,-1).astype(float)
        edge=m & ~ndi.binary_erosion(m,iterations=2)
        rgb[edge]=[255,220,0]
        for s,col in ((a,[255,0,0]),(b,[0,120,255])):
            if s is None: continue
            mm=sv==np.uint64(s); rgb[mm]=0.6*rgb[mm]+0.4*np.array(col)
        im=Image.fromarray(rgb.clip(0,255).astype(np.uint8)); ImageDraw.Draw(im).text((3,3),f'dz={dz}',fill=(255,0,0))
        ims.append(im)
    W,H=ims[0].size; A=Image.new('RGB',(W*len(ims),H))
    for i,im in enumerate(ims): A.paste(im,(i*W,0))
    A.save(out)
if __name__=='__main__':
    res=pickle.load(open('/work/.tmp/r14/contacts2.pkl','rb'))
    t=sys.argv[1]
    d=[d for tt,tg,d in res if tt==t and tg=='gt'][0]
    R=d['rows']; big=R[R[:,0]>=10]; i=np.argsort(big[:,3])[int(sys.argv[2]) if len(sys.argv)>2 else 0]
    p=big[i,4:7]; print(big[i])
    panel(t,p,out=f'/work/r14/em_{t}.png')
