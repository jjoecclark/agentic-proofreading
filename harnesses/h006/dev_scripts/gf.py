import json,sys,time
sys.path.insert(0,'/work'); sys.path.insert(0,'/work/harness')
from world_client import WorldClient
import geom, gapface
toks=json.load(open('/work/world_tokens.json'))
lab=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
tid=sys.argv[1]
st=json.load(open(f'/work/tasks/{tid}.json'))
a,b=st['neuroglancer']['layers'][1]['segments']
w=WorldClient(token=toks[tid]); t=time.time()
va,vb=geom.mesh_vertices(w,a),geom.mesh_vertices(w,b)
r=gapface.find_gap_face(w,a,b,va,vb,log=lambda m:None)
print(tid,lab[tid],None if r is None else (round(r['iou'],2),r['gap'],[round(x) for x in r['pa']]),round(time.time()-t),flush=True)
