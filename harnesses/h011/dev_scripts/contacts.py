import json, sys, time, numpy as np
sys.path.insert(0,'/work')
from world_client import WorldClient
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from concurrent.futures import ThreadPoolExecutor
toks=json.load(open('/work/world_tokens.json'))
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def clusters(pts, link=1000):
    if len(pts)==0: return []
    t=cKDTree(pts); pr=t.query_pairs(link, output_type='ndarray')
    n=len(pts); m=coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(n,n))
    k,lab=connected_components(m,directed=False)
    out=[]
    for c in range(k):
        p=pts[lab==c]; out.append((len(p), p.mean(0).round().tolist(), (p.max(0)-p.min(0)).round().tolist()))
    return sorted(out, key=lambda x:-x[0])
def f(tid):
    try:
        s=json.load(open(f'/work/tasks/{tid}.json'))
        w=WorldClient(token=toks[tid])
        segs=[int(x) for x in s['neuroglancer']['layers'][1]['segments']]
        ms=[w.mesh(r).vertices_nm_xyz for r in segs]
        # dedupe
        ms=[np.unique(m,axis=0) for m in ms]
        a,b=ms
        d,_=cKDTree(b).query(a, distance_upper_bound=200)
        ca=a[d<60]
        return {'tid':tid,'kind':labels[tid],'nv':[len(a),len(b)],'cl':clusters(ca)[:20], 'ncl':len(clusters(ca))}
    except Exception as e:
        return {'tid':tid,'err':repr(e)}
tids=[t for t,k in labels.items() if k in ('merge','no_merge')]
with ThreadPoolExecutor(12) as ex: res=list(ex.map(f,tids))
json.dump(res,open('/work/.tmp/contacts.json','w'))
