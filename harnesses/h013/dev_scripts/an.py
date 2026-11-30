import pickle,os,numpy as np
lab=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
rows=[]
for f in sorted(os.listdir('/work/.tmp/neck')):
    t=f[:-4]; d=pickle.load(open('/work/.tmp/neck/'+f,'rb'))
    rs=sorted(d['res'],key=lambda r:r['ratio'])
    if not rs: print(t,lab[t],'nores'); continue
    b=rs[0]
    mc=min(rs,key=lambda r:r['cut'])
    print(t,lab[t].ljust(8),d['n'],d['ncand'],'best ratio %.3f cut %.0f | min cut %.0f ratio %.2f'%(b['ratio'],b['cut'],mc['cut'],mc['ratio']), ' 2nd %.3f'%(rs[1]['ratio'] if len(rs)>1 else 9))
