import sys
from common import *
import soma, splitllm
t = sys.argv[1]
s, segs, w = task(t)
root = segs[0]
def f():
    v, mf = splitllm.load_mesh(w, root)
    G, pos = soma.l2_nx(w, root)
    blobs, allc = soma.find_blobs(w, root, v, thr=1200.0)
    return dict(v=v, f=mf, G=G, pos=pos, blobs=blobs, root=root)
d = cache(t, f)
print(t, len(d['v']), d['G'].number_of_nodes(), [(round(b['r']), np.round(b['p']).tolist()) for b in sorted(d['blobs'], key=lambda b:-b['r'])])
