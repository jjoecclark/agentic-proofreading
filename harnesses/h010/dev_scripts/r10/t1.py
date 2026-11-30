import sys; sys.path.insert(0,'/work/dev'); sys.path.insert(0,'/work/harness/dev_scripts/r9')
from setup import *; from local import *
t=sys.argv[1]; s=float(sys.argv[2]); d=load(t); W=window(d); fine=W['fine']
arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(fine,axis=0),axis=1))]
p=fine[np.argmin(np.abs(arc-s))]
im=render_local(d['v'],d['f'],p,arc_side_fn(fine,s),half=float(sys.argv[3]) if len(sys.argv)>3 else 4000)
im.save(f'/work/.tmp/loc_{t}_{int(s)}.png'); print(p)
