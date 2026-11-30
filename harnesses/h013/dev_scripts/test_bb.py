import sys, json, numpy as np, time
sys.path.insert(0,'/work'); sys.path.insert(0,'/work/harness')
from world_client import WorldClient
import split_heur as sh
toks=json.load(open('/work/world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
for tid in sys.argv[1:]:
    s=json.load(open(f'/work/tasks/{tid}.json')); w=WorldClient(token=toks[tid])
    r=int(s['neuroglancer']['layers'][1]['segments'][0])
    t=time.time(); G=sh.l2_graph(w,r); bb=sh.balanced_bridge(G)
    print(tid, labels[tid], G.number_of_nodes(), bb[2:], round(time.time()-t,1))
