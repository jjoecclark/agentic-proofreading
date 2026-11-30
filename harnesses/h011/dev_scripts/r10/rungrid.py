import sys; sys.path.insert(0,'/work/dev')
from grid import *
import anthropic
llm=anthropic.Anthropic()
truth={'t_97340ebf':[368536,246168,180540]}
for t in sys.argv[1:]:
    d=load(t); W=window(d)
    tiles,pts=build(d,W)
    G=sheet(tiles); G.save(f'/work/.tmp/grid_{t}.png')
    txt,j,u=ask(llm,G,len(tiles))
    print(t,len(tiles),G.size,j,u.input_tokens,u.output_tokens, flush=True)
    np.save(f'/work/.tmp/gridpts_{t}.npy',pts)
    open(f'/work/.tmp/gridtxt_{t}.txt','w').write(txt)
