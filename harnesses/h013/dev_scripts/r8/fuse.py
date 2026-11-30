import json,sys,time,numpy as np
sys.path.insert(0,'/work')
from world_client import WorldClient
from scipy import ndimage as ndi
toks=json.load(open('/work/world_tokens.json'))
def fetch(w,root,p,h=(4000,4000,2000)):
    p=np.asarray(p,float); h=np.asarray(h,float); box=[(p-h).tolist(),(p+h).tolist()]
    sv=w.supervoxels(box,(16,16,40)); S=sv.data_zyx; E=w.em(box,(16,16,40)).data_zyx
    u=np.unique(S); u=u[u!=0]
    if len(u)==0: return None
    r=np.asarray(w.roots(u)); ins=u[r==np.uint64(root)]
    M=np.isin(S,ins)
    return S,E,M,sv.origin_nm_xyz
def detect(S,E,M,dark_frac=0.62,min_part=300,min_touch=12):
    hits=[]
    for z in range(S.shape[0]):
        m=M[z]
        if m.sum()<2*min_part: continue
        s=S[z]; e=E[z].astype(np.float32)
        med=np.median(e[m])
        # sv boundaries inside mask
        bnd=np.zeros_like(m)
        for ax in (0,1):
            a=np.roll(s,1,ax); d=(a!=s)&m&np.roll(m,1,ax)
            if ax==0: d[0,:]=False
            else: d[:,0]=False
            bnd|=d
        darkb=bnd&(ndi.uniform_filter(e,3)<dark_frac*med)
        cut=ndi.binary_dilation(darkb,iterations=1)&m
        rest=m&~cut
        lab,n=ndi.label(rest)
        if n<2: continue
        sizes=ndi.sum(np.ones_like(lab),lab,range(1,n+1))
        outer=m&~ndi.binary_erosion(m,iterations=2)
        big=[i+1 for i in range(n) if sizes[i]>=min_part]
        if len(big)<2: continue
        # parts touching the outer boundary (not enclosed organelles)
        ok=[]
        for b in big:
            pb=lab==b
            if (pb&outer).sum()>=min_touch: ok.append(b)
        if len(ok)<2: continue
        # each pair of ok parts must be in same mask component and adjacent through the cut
        mlab,_=ndi.label(m)
        for i in range(len(ok)):
            for j in range(i+1,len(ok)):
                A=lab==ok[i]; B=lab==ok[j]
                if mlab[A][0]!=mlab[B][0]: continue
                iface=ndi.binary_dilation(A,iterations=2)&ndi.binary_dilation(B,iterations=2)&cut
                k=iface.sum()
                if k>=6:
                    yx=np.argwhere(iface).mean(0)
                    hits.append((z,int(yx[0]),int(yx[1]),int(k),int(sizes[ok[i]-1]),int(sizes[ok[j]-1])))
    return hits
if __name__=='__main__':
    t=sys.argv[1]; p=[float(x) for x in sys.argv[2:5]]
    d=np.load(f'/work/.tmp/c/{t}.npz'); w=WorldClient(token=toks[t])
    S,E,M,o=fetch(w,int(d['root']),p); h=detect(S,E,M)
    print(len(h)); 
    for x in h[:40]: print(x)
