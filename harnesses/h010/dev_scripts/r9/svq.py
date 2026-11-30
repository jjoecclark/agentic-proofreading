import sys,pickle,numpy as np
from setup import *
import svcut
t=sys.argv[1]; T=np.array([float(x) for x in sys.argv[2:5]])
d=load(t); W=window(d); boxes,mine,arc=pickle.load(open(f'/work/.tmp/dev/sv_{t}.pkl','rb'))
g=svcut.build_graph(boxes,mine); fine=W['fine']
s=lambda q: arc[int(np.argmin(np.linalg.norm(fine-q,axis=1)))]
print('truth s',round(s(T)),'dist path',round(np.linalg.norm(fine-T,axis=1).min()),'bridge',round(s(W['c'])), round(np.linalg.norm(W['c']-T)))
for kw in [dict(dark_frac=0.55,power=2),dict(dark_frac=0.7,power=4),dict(dark_frac=0.3,power=1),dict(dark_frac=0.8,power=6)]:
    r=svcut.mincut(*g,fine[0],fine[-1],**kw)
    print(kw,'cut s',round(s(r['center'])),'d',round(np.linalg.norm(r['center']-T)),'I',round(r['mean_I']),r['nvox'])
