import json,sys,time,numpy as np
sys.path.insert(0,'/work'); sys.path.insert(0,'/work/harness')
from world_client import WorldClient
import meshgraph as mg
tok=json.load(open('/work/world_tokens.json'))
R='/probe/results/055929_939458'
t=sys.argv[1]
info=json.loads(json.load(open(f'{R}/{t}/decision.json'))['notes'])
st=json.load(open(f'/work/tasks/{t}.json'))
r=int([s for l in st['neuroglancer']['layers'] if l['type']=='segmentation' for s in l['segments']][0])
w=WorldClient(token=tok[t])
A=np.array(info['blobs'][0][1:],float); B=np.array(info['blobs'][1][1:],float)
t0=time.time()
u,W=mg.build(w,r); path=mg.path_between(u,W,A,B)
print(t,len(u),len(path),time.time()-t0)
out,arc=mg.profile(u,W,path,step=1000)
print('arc',arc[-1], time.time()-t0)
for o in out:
    if o[2]: print('  %.0f sep %d %d rm %d'%(o[0]/1000,o[3],o[4],o[5]))
print('nsep',sum(o[2] for o in out),len(out))
