import json,time,sys,numpy as np, pickle, os
sys.path.insert(0,'/work'); sys.path.insert(0,'/work/harness')
from world_client import WorldClient
import neck
from concurrent.futures import ThreadPoolExecutor
def runtask(tid, maxc=400, nthr=8):
    out=f'/work/.tmp/neck/{tid}.pkl'
    if os.path.exists(out): return pickle.load(open(out,'rb'))
    st=json.load(open(f'/work/tasks/{tid}.json'))
    root=int(st['neuroglancer']['layers'][1]['segments'][0])
    w=WorldClient(token=json.load(open('/work/world_tokens.json'))[tid])
    t0=time.time()
    G,pos,ap=neck.build_graph(w,root)
    cands=neck.candidates_fast(G)
    res=[]
    def f(c):
        v,sizes=c
        try:
            comps=neck.components_without(G,v)
            r=neck.analyze(w,root,G,pos,v,comps)
            if r: r['sizes']=sizes[:3]
            return r
        except Exception as e:
            import traceback; traceback.print_exc(); return None
    with ThreadPoolExecutor(nthr) as ex:
        res=[r for r in ex.map(f,cands[:maxc]) if r]
    d={'n':G.number_of_nodes(),'ncand':len(cands),'res':res,'t':time.time()-t0}
    os.makedirs('/work/.tmp/neck',exist_ok=True); pickle.dump(d,open(out,'wb'))
    return d
if __name__=='__main__':
    for tid in sys.argv[1:]:
        d=runtask(tid)
        rs=sorted(d['res'],key=lambda r:r['ratio'])
        print(tid,d['n'],d['ncand'],len(d['res']),round(d['t']))
        for r in rs[:6]: print('   %.3f cut=%.0f fa=%.0f fb=%.0f sizes=%s'%(r['ratio'],r['cut'],r['fa'],r['fb'],r['sizes']))
