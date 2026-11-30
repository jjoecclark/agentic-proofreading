import sys,json
from common import *
from concurrent.futures import ThreadPoolExecutor
LAB=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def one(t):
    try:
        d=load(t); w=world(t); info=w.info()
        lo=np.array(info['bounds_nm_xyz'][0],float); cs=np.array(info['l2_chunk_size_nm_xyz'],float)
        idx={int(x):i for i,x in enumerate(d['ids'])}
        ch=np.floor((d['pos']-lo)/cs).astype(int)
        E=np.array([[idx[int(a)],idx[int(b)]] for a,b in d['edges']]) if len(d['edges']) else np.zeros((0,2),int)
        dif=np.abs(ch[E[:,0]]-ch[E[:,1]]).sum(1) if len(E) else np.zeros(0)
        jumps=E[dif!=1]
        out={'t':t,'kind':LAB[t],'n':len(d['pos']),'ne':len(E),'hist':np.bincount(dif.astype(int)).tolist()}
        if t in GT and len(jumps):
            c=np.array(GT[t]['c']); out['jd']=[round(float(np.linalg.norm((d['pos'][a]+d['pos'][b])/2-c))/1000,1) for a,b in jumps][:10]
        return out
    except Exception as e: return {'t':t,'err':str(e)}
ts=[t for t,k in LAB.items() if k=='split']+[t for t,k in LAB.items() if k=='no_split'][:40]
with ThreadPoolExecutor(6) as ex:
    for o in ex.map(one,ts): print(json.dumps(o),flush=True)
