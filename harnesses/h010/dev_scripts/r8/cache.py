import json, sys, numpy as np, pathlib
sys.path.insert(0,'/work/harness'); sys.path.insert(0,'/work')
from world_client import WorldClient
from concurrent.futures import ThreadPoolExecutor
toks=json.load(open('/work/world_tokens.json'))
lab=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
tids=[t for t,k in lab.items() if k in('split','no_split')]
def f(t):
    out=pathlib.Path(f'/work/.tmp/c/{t}.npz')
    if out.exists(): return
    st=json.load(open(f'/work/tasks/{t}.json'))
    seg=[l for l in st['neuroglancer']['layers'] if l['type']=='segmentation'][0]['segments'][0]
    w=WorldClient(token=toks[t])
    g=w.l2_graph(int(seg)); pos,ap=w.l2_positions(g.l2_ids)
    m=w.mesh(int(seg))
    np.savez_compressed(out,root=np.uint64(int(seg)),l2=np.asarray(g.l2_ids,np.uint64),edges=np.asarray(g.edges,np.uint64),pos=pos,ap=ap,v=m.vertices_nm_xyz,f=m.faces)
    print(t,lab[t],len(g.l2_ids),len(m.vertices_nm_xyz),flush=True)
with ThreadPoolExecutor(8) as ex: list(ex.map(f,tids))
