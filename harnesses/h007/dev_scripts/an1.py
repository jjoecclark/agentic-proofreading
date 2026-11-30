import json,glob,os,numpy as np
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
rows=[]
for f in glob.glob('/work/.tmp/soma/*.json'):
    t=os.path.basename(f)[:-5]; d=json.load(open(f))
    vr=sorted([c[2] for c in d['c']],reverse=True)
    rows.append((labels[t],t,d['nv'],vr))
for thr in [1200,1500,1800,2200]:
  for k in ['split','no_split']:
    cnt=[sum(v>=thr for v in r[3]) for r in rows if r[0]==k]
    print(thr,k,len(cnt),np.bincount(np.minimum(cnt,5)))
