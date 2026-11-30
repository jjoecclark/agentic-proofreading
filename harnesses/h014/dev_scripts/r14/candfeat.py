import sys,pickle,os
from common import *
sys.path.insert(0,'/work/harness/dev_scripts/r13')
from feat import graph
from cands2 import top_cands
from contacts2 import fetch, contacts
from concurrent.futures import ThreadPoolExecutor
def one(t):
    p=f'/work/.tmp/r14/cf_{t}.pkl'
    if os.path.exists(p): return t
    d=load(t); G=graph(d); pos=d['pos']; w=world(t)
    if len(pos)<251: return t
    cs=top_cands(G,pos,K=10)
    out=[]
    for m,a,b,c in cs:
        try:
            sv,em,msk,org=fetch(w,d['root'],c,half=(3000,3000,1200))
            rows,inner,nvox=contacts(sv,em,msk,org)
            out.append({'m':m,'a':a,'b':b,'c':c,'rows':rows,'inner':inner,'nvox':nvox})
        except Exception as e:
            out.append({'m':m,'a':a,'b':b,'c':c,'err':str(e)})
    pickle.dump(out,open(p,'wb')); print(t,len(out),flush=True); return t
LAB=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
ts=[t for t in GT]+sorted(t for t,k in LAB.items() if k=='no_split')
ts=ts[:int(sys.argv[1])]
with ThreadPoolExecutor(4) as ex: list(ex.map(one,ts))
