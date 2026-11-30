import sys,pickle,os
from common import *
from scan import scan
from concurrent.futures import ThreadPoolExecutor
def one(t):
    p=f'/work/.tmp/r14/scan_{t}.pkl'
    if os.path.exists(p): return t
    d=load(t,mesh=True); w=world(t)
    s=scan(w,d['root'],d['v'],log=lambda m: print(t,m,flush=True))
    pickle.dump(s,open(p,'wb')); return t
ts=sys.argv[1:]
with ThreadPoolExecutor(3) as ex: list(ex.map(one,ts))
