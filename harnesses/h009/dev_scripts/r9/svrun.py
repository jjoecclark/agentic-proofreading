import sys,time,pickle,numpy as np
sys.path.insert(0,'/work/harness')
from setup import *
import svcut
t=sys.argv[1]; d=load(t); W=window(d); w=WorldClient(token=toks[t])
fn=f'/work/.tmp/dev/sv_{t}.pkl'
t0=time.time()
if os.path.exists(fn): boxes,mine,arc=pickle.load(open(fn,'rb'))
else:
    boxes,mine,arc=svcut.collect(w,d['root'],W['fine']); pickle.dump((boxes,mine,arc),open(fn,'wb'))
t1=time.time()
g=svcut.build_graph(boxes,mine)
r=svcut.mincut(*g,W['fine'][0],W['fine'][-1])
fine=W['fine']; 
s=lambda q: arc[int(np.argmin(np.linalg.norm(fine-q,axis=1)))]
print(t,'boxes',len(boxes),'fetch',round(t1-t0),'cyto',round(g[3]),'flow',round(r['flow'],1),'nvox',r['nvox'],'meanI',round(r['mean_I']),'cut s',round(s(r['center'])),'bridge s',round(s(W['c'])),'len',round(arc[-1]),'dist2path',round(np.linalg.norm(fine-r['center'],axis=1).min()),flush=True)
