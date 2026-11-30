import sys, pickle
from common import *
from concurrent.futures import ThreadPoolExecutor
def fetch(w, r, c, half=(2000,2000,800)):
    c=np.asarray(c,float); h=np.asarray(half,float)
    box=[(c-h).tolist(),(c+h).tolist()]
    V=w.supervoxels(box,(16,16,40)); sv=V.data_zyx
    em=w.em(box,(8,8,40)).data_zyx.astype(np.float32)
    seg=w.segmentation(box,(16,16,40)).data_zyx
    Z=min(sv.shape[0],em.shape[0]); Y=min(sv.shape[1],em.shape[1]//2); X=min(sv.shape[2],em.shape[2]//2)
    sv=sv[:Z,:Y,:X]; seg=seg[:Z,:Y,:X]; em=em[:Z,:2*Y,:2*X].reshape(Z,Y,2,X,2).mean((2,4))
    return sv, em, seg==np.uint64(r), np.asarray(V.origin_nm_xyz,float)
def contacts(sv, em, m, org):
    out={}
    for ax in range(3):
        a=[slice(None)]*3; b=[slice(None)]*3; a[ax]=slice(0,-1); b[ax]=slice(1,None)
        A=sv[tuple(a)]; B=sv[tuple(b)]; ok=m[tuple(a)]&m[tuple(b)]&(A!=B)
        idx=np.argwhere(ok)
        ea=em[tuple(a)][ok]; eb=em[tuple(b)][ok]
        lo=np.minimum(A[ok],B[ok]); hi=np.maximum(A[ok],B[ok])
        for x,y,e1,e2,(z,yy,xx) in zip(lo,hi,ea,eb,idx):
            k=(int(x),int(y)); o=out.setdefault(k,[0,0,0,0.0,np.zeros(3)])
            o[ax]+=1; o[3]+=min(e1,e2); o[4]+=org+np.array([xx*16,yy*16,z*40])
    inner=float(np.median(em[m])) if m.any() else np.nan
    rows=[]
    for k,(a,b,c,s,p) in out.items():
        n=a+b+c; rows.append([n,a+b,c,s/n/inner,*(p/n)])
    return np.array(rows), inner, int(m.sum())
def one(args):
    t,p,tag=args
    try:
        w=world(t); d=load(t)
        sv,em,m,org=fetch(w,d['root'],p)
        rows,inner,nvox=contacts(sv,em,m,org)
        return t,tag,{'c':p,'inner':inner,'nvox':nvox,'rows':rows}
    except Exception as e:
        return t,tag,str(e)
if __name__=='__main__':
    rng=np.random.default_rng(0); jobs=[]
    for t,g in GT.items():
        if not g['verified']: continue
        d=load(t); jobs.append((t,g['c'],'gt'))
        pos=d['pos']; far=np.where(np.linalg.norm(pos-np.array(g['c']),axis=1)>10000)[0]
        for i in rng.choice(far,4,replace=False): jobs.append((t,pos[i].tolist(),'rnd'))
    res=[]
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(one,jobs): res.append(r)
    pickle.dump(res,open('/work/.tmp/r14/contacts2.pkl','wb'))
