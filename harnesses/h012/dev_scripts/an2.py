import json,glob,os,numpy as np
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
for f in sorted(glob.glob('/work/.tmp/soma/*.json')):
    t=os.path.basename(f)[:-5]; d=json.load(open(f))
    c=[x for x in d['c'] if x[2]>=1200]
    if len(c)>=2:
        P=np.array([x[0] for x in c]); 
        D=np.linalg.norm(P[:,None]-P[None],axis=2)
        print(labels[t],t,d['nv'],[round(x[2]) for x in c], 'd01=%.1f'%(D[0,1]/1000), 'mind=%.1f'%(D[D>0].min()/1000))
