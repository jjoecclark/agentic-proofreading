import sys, json
sys.path.insert(0,'/work/r14'); sys.path.insert(0,'/work/harness/dev_scripts/r13')
from common import *
import networkx as nx
from scipy.spatial import cKDTree
from PIL import Image
import splitllm as S
from arms_study import arm_list
from feat import graph
ARMS=json.load(open('/work/harness/data/split_arms_r13.json'))
def sides(t):
    d=load(t,mesh=True); G=graph(d); pos=d['pos']; kd=cKDTree(pos); c=np.array(GT[t]['c'])
    arms=arm_list(G,pos,kd,c)[:5]
    a=ARMS[t]; k=[k for k,r in a['result'].items() if r=='HIT'][0]
    A,B=a['parts'][int(k)]
    Bn=set().union(*[arms[i]['nodes'] for i in B])
    return d,G,pos,c,Bn
def render(t, out):
    d,G,pos,c,Bn=sides(t); v,f=d['v'],d['f']; tr=cKDTree(pos)
    Barr=np.array(sorted(Bn))
    red,blue=[[225,35,35]],[[35,85,225]]
    ims=[]
    for hh in (None,30000,8000):
        if hh is None: lo,hi=v.min(0),v.max(0); st=max((hi-lo).max()/1300,100)
        else: lo,hi=c-hh,c+hh; st=40 if hh<10000 else 80
        p,n,_=S.surface_samples(v,f,lo,hi,step_nm=st)
        col=np.where(np.isin(tr.query(p)[1],Barr)[:,None],red,blue)
        row=[S.shaded_image(p,n,ax,lo,hi,size=500,base=col,marks=[(c,'',(0,170,0))]) for ax in ((0,1),(0,2),(1,2))]
        R=Image.new('RGB',(1500,500),'white')
        for i,im in enumerate(row): R.paste(im,(500*i,0))
        ims.append(R)
    A=Image.new('RGB',(1500,1500),'white')
    for i,im in enumerate(ims): A.paste(im,(0,500*i))
    A.save(out)
if __name__=='__main__':
    for t in sys.argv[1:]: render(t,f'/work/r14/img_{t}.png'); print(t, len(load(t)['pos']))
