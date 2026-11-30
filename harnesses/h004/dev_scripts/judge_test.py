import json, sys, numpy as np, os
sys.path.insert(0,'/work'); sys.path.insert(0,'/work/harness')
from world_client import WorldClient
from concurrent.futures import ThreadPoolExecutor
import iface, anthropic
toks=json.load(open('/work/world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
c=json.load(open('/work/.tmp/cands.json'))
ver=sys.argv[1]; nsamp=int(sys.argv[2])
items=[(t,i,x) for t,cl in c.items() if len(cl)>=2 for i,x in enumerate(cl) if x['ratio'] and x['ratio']>=0.88]
llm=anthropic.Anthropic()
def f(it):
    t,i,x=it
    s=json.load(open(f'/work/tasks/{t}.json')); w=WorldClient(token=toks[t]); a,b=map(int,s['neuroglancer']['layers'][1]['segments'])
    p=f'/work/.tmp/render_{ver}_{t}_{i}.png'
    if not os.path.exists(p):
        png=(iface.render_pair if ver=='v1' else iface.render_pair_v2)(w,a,b,x['center'])
        open(p,'wb').write(png)
    png=open(p,'rb').read()
    ps=[iface.same_cell_prob(llm,png,log=lambda m:None) for _ in range(nsamp)]
    return t,i,labels[t],x['n'],round(x['ratio'],2),ps
with ThreadPoolExecutor(8) as ex:
    res=list(ex.map(f,items))
for r in sorted(res,key=lambda r:-np.mean([p for p in r[5] if p is not None] or [0])): print(r[2],r[0],r[1],r[3],r[4],r[5],round(np.mean([p for p in r[5] if p is not None] or [0]),3))
json.dump(res,open(f'/work/.tmp/judge_{ver}.json','w'))
