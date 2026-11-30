import json,sys,base64,io,numpy as np,anthropic
sys.path.insert(0,'/work/.tmp/dev'); sys.path.insert(0,'/work')
from em2 import render, WorldClient, toks
t=sys.argv[1]; p=[float(x) for x in sys.argv[2:5]]
d=np.load(f'/work/.tmp/c/{t}.npz'); w=WorldClient(token=toks[t])
im=render(w,int(d['root']),p,half=3000,dzs=(-10,-5,0,5,10),res=8,out='q.png') if False else None
from PIL import Image
render(w,int(d['root']),p,half=3000,dzs=(-10,-5,0,5,10),res=16,out='q.png')
b=open('q.png','rb').read()
llm=anthropic.Anthropic()
SYS="""You are an expert FlyWire proofreader looking at FAFB serial-section EM (16 nm pixels, 40 nm sections). One segment is tinted red with a bright red outline. The 5 panels are sections 200 nm apart (left to right), each 6 x 6 um centred on the same xy point. Decide whether the red segment here contains a FALSE MERGE: two different cells' profiles joined into one segment, visible as a red region that is split by a continuous dark cell membrane into two profiles, or a neurite that crosses/abuts another one and both are red. Mitochondria, vesicles and other organelles inside one profile are not merges. Answer briefly, then JSON on the last line: {"merge": true/false, "confidence": 0-100, "where": "short description"}"""
r=llm.messages.create(model='claude-opus-5-5',max_tokens=1500,output_config={"effort":"medium"},system=SYS,messages=[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":base64.b64encode(b).decode()}},{"type":"text","text":"Is there a false merge in the red segment?"}]}])
print("".join(x.text for x in r.content if x.type=='text')); print(r.usage)
