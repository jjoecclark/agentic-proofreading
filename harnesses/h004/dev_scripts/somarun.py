import numpy as np, sys, json
from multiprocessing import Pool
sys.path.insert(0,'.')
from somavox import somas, labels
def f(t):
    v=np.load(f'/work/.tmp/mesh/{t}.npz')['v0']
    return t, labels[t], somas(v, res=400.0, rmin=1600.0)
if __name__=='__main__':
    tids=[t for t,k in sorted(labels.items()) if k in ('split','no_split')]
    out={}
    with Pool(16) as p:
        for t,k,s in p.imap_unordered(f,tids):
            out[t]=(k,s); print(t,k,len(s),[(round(a),[round(c/1000) for c in b],n) for a,b,n in s[:4]],flush=True)
    json.dump(out,open('/work/.tmp/somas.json','w'))
