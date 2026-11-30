import json,sys,os,pickle,numpy as np,time; sys.path.insert(0,'/work'); sys.path.insert(0,'/work/harness')
from world_client import WorldClient
from scipy import ndimage
from concurrent.futures import ThreadPoolExecutor
import geom
toks=json.load(open('world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def blank_sections(w, pos, ncol=3):
    zlo,zhi=pos[:,2].min()-3000,pos[:,2].max()+3000
    rng=np.random.default_rng(0)
    pts=pos[rng.choice(len(pos),min(ncol,len(pos)),replace=False)]
    votes={}
    for p in pts:
        h=np.array([160,160,0])
        vol=w.segmentation([[p[0]-160,p[1]-160,zlo],[p[0]+160,p[1]+160,zhi]],(16,16,40))
        v=vol.data_zyx; nz=(v!=0).reshape(len(v),-1).any(1)
        z0=vol.origin_nm_xyz[2]
        for i in np.nonzero(~nz)[0]:
            # require tissue on both sides within 5 slices
            if nz[max(0,i-6):i].any() and nz[i+1:i+7].any():
                zi=int(round((z0+40*i)/40)); votes[zi]=votes.get(zi,0)+1
    return sorted(z for z,c in votes.items() if c>=2 or len(pts)==1)
def runs(zs):
    out=[]
    for z in zs:
        if out and z==out[-1][1]+1: out[-1][1]=z
        else: out.append([z,z])
    return out
def crossing(w,S,c,z1,z2,h=1000):
    zb,za=z1-1,z2+1
    vol=w.segmentation([[c[0]-h,c[1]-h,(zb-2)*40],[c[0]+h,c[1]+h,(za+3)*40]],(16,16,40))
    v=vol.data_zyx; iz=lambda z:int(round(z-(vol.origin_nm_xyz[2]/40)))
    # find actual nonblank slices around
    nzs=[i for i in range(len(v)) if (v[i]!=0).mean()>0.05]
    ib=max([i for i in nzs if i<=iz(zb)],default=None); ia=min([i for i in nzs if i>=iz(za)],default=None)
    if ib is None or ia is None: return None
    Sb=v[ib]==S; Sa=v[ia]==S
    r=dict(nb=int(Sb.sum()),na=int(Sa.sum()))
    if r['nb']==0 or r['na']==0: return r
    r['iou']=float((Sb&Sa).sum()/(Sb|Sa).sum())
    # where S below, what's above
    ab=v[ia][Sb]; r['b_up_S']=float((ab==S).mean()); r['b_up_other']=float(((ab!=S)&(ab!=0)).mean())
    ba=v[ib][Sa]; r['a_dn_S']=float((ba==S).mean()); r['a_dn_other']=float(((ba!=S)&(ba!=0)).mean())
    # per component
    comps=[]
    for M,O,tag in ((Sb,v[ia],'b'),(Sa,v[ib],'a')):
        lab,n=ndimage.label(M)
        for k in range(1,n+1):
            mk=lab==k
            if mk.sum()<15: continue
            o=O[mk]; vals,cnt=np.unique(o[o!=0],return_counts=True)
            top=[(('S' if vv==S else 'X'),int(cc)) for vv,cc in sorted(zip(vals,cnt),key=lambda x:-x[1])[:2]]
            yx=np.argwhere(mk).mean(0)
            comps.append((tag,int(mk.sum()),float((o==S).mean()),top,[float(vol.origin_nm_xyz[0]+16*yx[1]),float(vol.origin_nm_xyz[1]+16*yx[0])]))
    r['comps']=comps
    return r
def f(t):
    out=f'/work/.tmp/sg/{t}.pkl'
    if os.path.exists(out): return
    try:
        s=json.load(open(f'tasks/{t}.json')); w=WorldClient(token=toks[t]); S=np.uint64(int(s['neuroglancer']['layers'][1]['segments'][0]))
        d=np.load(f'/work/.tmp/l2/{t}.npz'); pos=d['pos0']
        bl=blank_sections(w,pos)
        rr=runs(bl)
        v=geom.mesh_vertices(w,int(S))
        res=[]
        for z1,z2 in rr:
            m=(v[:,2]>(z1-1)*40-300)&(v[:,2]<(z2+1)*40+300)
            cl=geom.cluster_points(v[m],link=600)
            for c in cl[:12]:
                res.append(dict(z=(z1,z2),n=c['n'],c=c['center'].tolist(),x=crossing(w,S,c['center'],z1,z2)))
        pickle.dump(dict(bl=bl,res=res),open(out,'wb'))
    except Exception as e: print(t,repr(e),flush=True)
os.makedirs('/work/.tmp/sg',exist_ok=True)
tids=sys.argv[1:]
with ThreadPoolExecutor(16) as ex: list(ex.map(f,tids))
