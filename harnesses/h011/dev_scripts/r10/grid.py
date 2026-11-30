import sys, json, re, numpy as np
sys.path.insert(0,'/work/dev'); sys.path.insert(0,'/work/harness/dev_scripts/r9'); sys.path.insert(0,'/work/harness')
from setup import *
import splitllm as S, splitwin
from PIL import Image, ImageDraw
STEP=2000.0; HALF=3500.0; TS=260
def cands(fine):
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(fine,axis=0),axis=1))]
    ss=np.arange(3000, arc[-1]-2999, STEP)
    return arc, ss
def tile(lu, lf, lab, p, half=HALF):
    lo,hi=p-half,p+half
    pts,nrm,fi=S.surface_samples(lu,lf,lo,hi,step_nm=25)
    col=np.array([[170,170,170],[225,35,35],[35,85,225]],float)[lab[lf[fi,0]]] if len(fi) else None
    ims=[S.shaded_image(pts,nrm,ax,lo,hi,size=TS,base=col,marks=[(p,"",(0,170,0))]) for ax in ((0,1),(0,2),(1,2))]
    B=Image.new('RGB',(3*TS+8,TS),'white')
    for i,im in enumerate(ims): B.paste(im,(i*(TS+4),0))
    return B
def build(d, W):
    v,f=d['v'],d['f']; fine=W['fine']; c=W['c']
    lo=np.minimum(np.minimum(W['ma'],W['mb']),c-20000)-3000; hi=np.maximum(np.maximum(W['ma'],W['mb']),c+20000)+3000
    lu,le,lf=splitwin.local_graph(v,f,lo,hi)
    arc,ss=cands(fine)
    tiles=[]; pts=[]
    for s in ss:
        p=splitwin.at(fine,arc,s)
        lab=splitwin.cut_sides(lu,le,W['ma'],W['mb'],p)
        if lab is None: lab=splitwin.arc_sides(lu,fine,arc,s)
        tiles.append(tile(lu,lf,lab,p)); pts.append(p)
    return tiles, np.array(pts)
def sheet(tiles, start=1):
    ncol=2; rows=(len(tiles)+1)//2; tw,th=tiles[0].size
    G=Image.new('RGB',(ncol*(tw+30),rows*(th+24)),'white'); D=ImageDraw.Draw(G)
    for i,t in enumerate(tiles):
        r,cc=divmod(i,ncol); x=cc*(tw+30); y=r*(th+24)
        D.text((x+4,y+4),f"#{i+start}",fill=(0,0,0)); G.paste(t,(x,y+20))
    return G
PROMPT=open('/work/dev/prompt_grid.txt').read()
def ask(llm, G, n, effort='medium'):
    import anthropic
    content=[{"type":"text","text":f"Candidates #1-#{n}, in order along the path from the red end of the window to the blue end."},
             S.img_block(S.png(G)),{"type":"text","text":"Answer as instructed."}]
    msg=llm.messages.create(model='claude-opus-5-5',max_tokens=4000,output_config={"effort":effort},
        system=[{"type":"text","text":PROMPT,"cache_control":{"type":"ephemeral"}}],messages=[{"role":"user","content":content}])
    txt="".join(b.text for b in msg.content if b.type=="text")
    m=re.findall(r"\{[^{}]*\}",txt)
    return txt, (json.loads(m[-1]) if m else None), msg.usage
