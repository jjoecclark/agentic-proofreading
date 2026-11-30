import json, sys, time, numpy as np
sys.path.insert(0,'/work')
from world_client import WorldClient
from concurrent.futures import ThreadPoolExecutor
toks=json.load(open('/work/world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def f(tid):
    try:
        s=json.load(open(f'/work/tasks/{tid}.json'))
        w=WorldClient(token=toks[tid])
        segs=s['neuroglancer']['layers'][1]['segments']
        out={'tid':tid,'kind':labels[tid],'ts':s['timestamp_utc'],'segs':[]}
        for r in segs:
            g=w.l2_graph(int(r))
            pos,ap=w.l2_positions(g.l2_ids)
            out['segs'].append({'n_l2':len(g.l2_ids),'n_e':len(g.edges),
               'ext':(pos.max(0)-pos.min(0)).tolist(),'cen':pos.mean(0).tolist()})
        return out
    except Exception as e:
        return {'tid':tid,'err':repr(e)}
tids=list(labels)
with ThreadPoolExecutor(16) as ex:
    res=list(ex.map(f,tids))
json.dump(res,open('/work/.tmp/feat.json','w'))
