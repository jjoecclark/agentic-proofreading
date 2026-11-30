import json, sys, numpy as np, os
sys.path.insert(0,'/work')
from world_client import WorldClient
from concurrent.futures import ThreadPoolExecutor
toks=json.load(open('/work/world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def f(tid):
    out=f'/work/.tmp/l2/{tid}.npz'
    if os.path.exists(out): return
    s=json.load(open(f'/work/tasks/{tid}.json'))
    w=WorldClient(token=toks[tid])
    segs=s['neuroglancer']['layers'][1]['segments']
    d={}
    for k,r in enumerate(segs):
        g=w.l2_graph(int(r)); pos,ap=w.l2_positions(g.l2_ids)
        d[f'ids{k}']=g.l2_ids; d[f'edges{k}']=g.edges; d[f'pos{k}']=pos; d[f'ap{k}']=ap
    np.savez(out,**d)
tids=[t for t,k in labels.items() if k in sys.argv[1].split(',')]
with ThreadPoolExecutor(16) as ex: list(ex.map(f,tids))
