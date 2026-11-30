import pickle,glob,numpy as np,json
GT=json.load(open('/work/harness/data/split_gt_r12.json'))
def f(x):
    R=x.get('rows')
    if R is None or len(R)==0: return dict(md=1.5,nd=0,zf=0,ncont=0)
    big=R[R[:,0]>=10]
    return dict(md=big[:,3].min() if len(big) else 1.5, nd=int((big[:,3]<0.4).sum()), ncont=len(R), nvox=x['nvox'])
for p in sorted(glob.glob('/work/.tmp/r14/cf_*.pkl')):
    t=p.split('cf_')[1][:-4]; L=pickle.load(open(p,'rb'))
    if t not in GT: continue
    c=np.array(GT[t]['c'])
    s=[]
    for i,x in enumerate(L):
        F=f(x); dd=np.linalg.norm(np.array(x['c'])-c)/1000
        s.append(f"{i}:{dd:.0f}{'*' if dd<3 else ''}|{F['md']:.2f}|{F['nd']}")
    print(t,GT[t]['verified'],' '.join(s))
