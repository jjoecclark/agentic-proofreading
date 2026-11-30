import sys,pickle,base64,io,re,json
from common import *
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import anthropic
from concurrent.futures import ThreadPoolExecutor
SYS=open('/work/r14/p_em.txt').read()
cl=anthropic.Anthropic()
def panel(t,p,half=1200,nz=(-2,-1,0,1,2)):
    w=world(t); r=load(t)['root']; p=np.asarray(p,float); ims=[]
    for dz in nz:
        q=p+[0,0,40*dz]; box=[(q-[half,half,20]).tolist(),(q+[half,half,20]).tolist()]
        em=w.em(box,(8,8,40)).data_zyx[0].astype(np.uint8)
        seg=w.segmentation(box,(16,16,40)).data_zyx[0]
        seg=np.kron(seg,np.ones((2,2),seg.dtype)); H=min(em.shape[0],seg.shape[0]); W=min(em.shape[1],seg.shape[1])
        em=em[:H,:W]; m=seg[:H,:W]==np.uint64(r)
        rgb=np.stack([em]*3,-1).astype(np.uint8)
        edge=m & ~ndi.binary_erosion(m,iterations=2); rgb[edge]=[255,220,0]
        im=Image.fromarray(rgb); dr=ImageDraw.Draw(im); cx,cy=W/2,H/2
        dr.ellipse([cx-14,cy-14,cx+14,cy+14],outline=(0,220,0),width=2); dr.text((3,3),f'z{dz:+d}',fill=(255,0,0))
        ims.append(im)
    W,H=ims[0].size; A=Image.new('RGB',(W*len(ims),H),'white')
    for i,im in enumerate(ims): A.paste(im,(i*W,0))
    return A
def ask(im,n=1):
    b=io.BytesIO(); im.save(b,'PNG'); data=base64.b64encode(b.getvalue()).decode()
    out=[]
    for _ in range(n):
        r=cl.messages.create(model='claude-opus-5-5',max_tokens=1500,system=[{'type':'text','text':SYS,'cache_control':{'type':'ephemeral'}}],
            messages=[{'role':'user','content':[{'type':'image','source':{'type':'base64','media_type':'image/png','data':data}},{'type':'text','text':'Sections z-2..z+2. Is there a false merge at the green circle?'}]}],
            output_config={'effort':'low'})
        txt=''.join(x.text for x in r.content if x.type=='text'); m=re.findall(r'P:\s*(\d+)',txt)
        out.append(float(m[-1]) if m else None)
    return out
def pick(d):
    R=d['rows']
    if R.ndim<2: return None
    big=R[(R[:,0]>=10)&(R[:,3]>0.05)]
    if len(big)==0: return None
    return big[np.argmin(big[:,3]),4:7]
if __name__=='__main__':
    res=pickle.load(open('/work/.tmp/r14/contacts2.pkl','rb'))
    jobs=[]; seen={}
    for t,tag,d in res:
        if tag=='rnd':
            seen[t]=seen.get(t,0)+1
            if seen[t]>2: continue
        p=pick(d)
        if p is not None: jobs.append((t,tag,p))
    jobs=jobs[:int(sys.argv[1])]
    def one(j):
        t,tag,p=j
        try:
            im=panel(t,p); im.save(f'/work/.tmp/r14/emp_{t}_{tag}_{int(p[0])}.png'); return t,tag,ask(im)
        except Exception as e: return t,tag,str(e)
    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(one,jobs): print(json.dumps(r),flush=True)
