import sys; sys.path.insert(0,'/work/dev')
from grid import *
import anthropic
from concurrent.futures import ThreadPoolExecutor
llm=anthropic.Anthropic()
known={'t_97340ebf':('p',[368536,246168,180540]),'t_3e4ba717':('p',[452216,291296,164720]),
 't_0df0b3e5':('b',None),'t_93c3dd16':('b',None),'t_e480ed69':('b',None),'t_a68669f5':('m',None),'t_fac071b2':('m',None)}
def truth(t,d,W):
    k,P=known.get(t,(None,None))
    if k=='p': return np.array(P,float)
    if k=='b': return W['c']
    if k=='m':
        c=W['c'];lo=np.minimum(np.minimum(W['ma'],W['mb']),c-20000)-3000; hi=np.maximum(np.maximum(W['ma'],W['mb']),c+20000)+3000
        return splitwin.mesh_mincut(d['v'],d['f'],W['ma'],W['mb'],lo,hi)[0]
    return None
def one(t):
    d=load(t); W=window(d); tiles,pts=build(d,W); G=sheet(tiles)
    T=truth(t,d,W); dist=None if T is None else np.round(np.linalg.norm(pts-T,axis=1)/1000,1)
    res=[]
    for _ in range(int(sys.argv[1])):
        txt,j,u=ask(llm,G,len(tiles)); res.append(j)
    return t,dist,res
with ThreadPoolExecutor(4) as ex:
    for t,dist,res in ex.map(one, sys.argv[2:]):
        print(t, 'dist(um) per cand:', None if dist is None else list(dist), flush=True)
        for j in res: print('   ', j, None if (dist is None or not j) else [dist[j[k]-1] for k in ('best','second','third') if 1<=j.get(k,0)<=len(dist)], flush=True)
