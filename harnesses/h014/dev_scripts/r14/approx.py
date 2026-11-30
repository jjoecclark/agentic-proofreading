import json, sys, numpy as np
sys.path.insert(0,'/work')
from world_client import WorldClient
from concurrent.futures import ThreadPoolExecutor
TOK=json.load(open('/work/world_tokens.json'))
LAB=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
GT=json.load(open('/work/harness/data/split_gt_r12.json'))
def root(t):
    s=json.load(open(f'/work/tasks/{t}.json'))
    return [x for l in s['neuroglancer']['layers'] if l.get('type')=='segmentation' for x in l['segments']]
def f(t):
    try:
        w=WorldClient(token=TOK[t]); r=int(root(t)[0]); g=w.l2_graph(r)
        pos,ap=w.l2_positions(g.l2_ids); pos=np.asarray(pos); ap=np.asarray(ap)
        out={'t':t,'kind':LAB[t],'n':len(ap),'na':int(ap.sum())}
        if t in GT:
            c=np.array(GT[t]['c']); d=np.linalg.norm(pos-c,axis=1)
            out['dmin_ap']=float(d[ap].min()) if ap.any() else None
            out['frac_ap_within5']=float((d[ap]<5000).mean()) if ap.any() else None
            out['frac_all_within5']=float((d<5000).mean())
        return out
    except Exception as e: return {'t':t,'err':str(e)}
ts=[t for t,k in LAB.items() if k=='split']+[t for t,k in LAB.items() if k=='no_split'][:50]
with ThreadPoolExecutor(8) as ex:
    for o in ex.map(f,ts): print(json.dumps(o),flush=True)
