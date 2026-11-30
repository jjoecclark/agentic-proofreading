import json, sys, base64, numpy as np, anthropic, time
sys.path.insert(0,'/work'); sys.path.insert(0,'/work/.tmp')
from world_client import WorldClient
from render_ab import render
from concurrent.futures import ThreadPoolExecutor
toks=json.load(open('/work/world_tokens.json'))
client=anthropic.Anthropic()
PROMPT=open('/work/.tmp/prompt_ab.txt').read()
def ask(png):
    msg=client.messages.create(model='claude-opus-5-5',max_tokens=1500,output_config={'effort':__import__('os').environ.get('EFFORT','low')},
      system=[{'type':'text','text':PROMPT,'cache_control':{'type':'ephemeral'}}],
      messages=[{'role':'user','content':[{'type':'image','source':{'type':'base64','media_type':'image/png','data':base64.b64encode(png).decode()}},{'type':'text','text':'Answer with the JSON only.'}]}])
    txt=''.join(b.text for b in msg.content if b.type=='text'); return txt, msg.usage
def job(item):
    tid,kind,k,label=item
    R=json.load(open(f'/work/.tmp/iface2_{kind}.json')); t=[x for x in R if x[0]==tid][0]
    c=t[2][k][1]; s=json.load(open(f'/work/tasks/{tid}.json')); w=WorldClient(token=toks[tid])
    a,b=[int(x) for x in s['neuroglancer']['layers'][1]['segments']]
    png,adj=render(w,a,b,c)
    open(f'/work/.tmp/llm/{tid}_{k}.png','wb').write(png)
    txt,u=ask(png)
    return tid,k,label,txt,u.output_tokens,u.input_tokens,u.cache_read_input_tokens
items=json.load(open(sys.argv[1]))
with ThreadPoolExecutor(6) as ex:
    for r in ex.map(job,items): print(json.dumps(r[:5]+r[5:],default=str),flush=True)
