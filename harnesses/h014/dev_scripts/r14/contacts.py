import sys
from common import *
from concurrent.futures import ThreadPoolExecutor
def fetch(w, r, c, half=(1500,1500,600)):
    c=np.asarray(c,float); h=np.asarray(half,float)
    box=[(c-h).tolist(),(c+h).tolist()]
    sv=w.supervoxels(box,(16,16,40)).data_zyx
    em=w.em(box,(8,8,40)).data_zyx.astype(np.float32)
    Z=min(sv.shape[0],em.shape[0]); Y=min(sv.shape[1],em.shape[1]//2); X=min(sv.shape[2],em.shape[2]//2)
    sv=sv[:Z,:Y,:X]; em=em[:Z,:2*Y,:2*X].reshape(Z,Y,2,X,2).mean((2,4))
    u=np.unique(sv); u=u[u!=0]
    rr=np.asarray(w.roots(u),np.uint64)
    mine=set(u[rr==np.uint64(r)].tolist())
    return sv, em, mine
def contacts(sv, em, mine):
    m=np.isin(sv, np.fromiter(mine,np.uint64)) if mine else np.zeros(sv.shape,bool)
    out={}
    for ax in range(3):
        a=[slice(None)]*3; b=[slice(None)]*3; a[ax]=slice(0,-1); b[ax]=slice(1,None)
        A=sv[tuple(a)]; B=sv[tuple(b)]; ok=m[tuple(a)]&m[tuple(b)]&(A!=B)
        ea=em[tuple(a)][ok]; eb=em[tuple(b)][ok]
        lo=np.minimum(A[ok],B[ok]); hi=np.maximum(A[ok],B[ok])
        for x,y,e1,e2 in zip(lo,hi,ea,eb):
            k=(int(x),int(y)); o=out.setdefault(k,[0,0,0,0.0])
            o[ax]+=1; o[3]+=min(e1,e2)
    inner=float(np.median(em[m])) if m.any() else np.nan
    return out, inner, int(m.sum())
def summarize(out, inner):
    rows=[]
    for k,(nx_,ny,nz,s) in out.items():
        n=nx_+ny+nz; rows.append((n, s/n/inner, nx_+ny, nz))
    return rows
def one(args):
    t,p,tag=args
    try:
        w=world(t); d=load(t)
        sv,em,mine=fetch(w,d['root'],p)
        if em is None: return t,tag,None
        out,inner,nvox=contacts(sv,em,mine)
        return t,tag,{'inner':inner,'nvox':nvox,'rows':summarize(out,inner)}
    except Exception as e:
        return t,tag,str(e)
if __name__=='__main__':
    import pickle
    rng=np.random.default_rng(0); jobs=[]
    for t,g in GT.items():
        if not g['verified']: continue
        d=load(t); jobs.append((t,g['c'],'gt'))
        pos=d['pos']; far=np.where(np.linalg.norm(pos-np.array(g['c']),axis=1)>10000)[0]
        for i in rng.choice(far,4,replace=False): jobs.append((t,pos[i].tolist(),'rnd'))
    res=[]
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(one,jobs): res.append(r); print(r[0],r[1],type(r[2]).__name__,flush=True)
    pickle.dump(res,open('/work/.tmp/r14/contacts.pkl','wb'))
