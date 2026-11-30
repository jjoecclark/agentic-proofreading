import json,numpy as np
M=json.load(open('/work/.tmp/iface2_merge.json')); N=json.load(open('/work/.tmp/iface2_no_merge.json'))
def vals(t,res,f,minnb=0):
    return [(c[2][res][f] if isinstance(c[2],dict) and c[2].get(res) and c[2][res]['nb']>=minnb else -1) for c in t[2]]
for res in ['s16','s8']:
  for f in ['f1','f2','med']:
    for minnb in [0,20,50]:
      for th in [0.88,0.9,0.92,0.95]:
        nm=sum(1 for t in N if t[1]>=2 and max(vals(t,res,f,minnb)+[-1])>=th)
        nm1=sum(1 for t in N if t[1]==1 and max(vals(t,res,f,minnb)+[-1])>=th)
        mm=[t[0] for t in M if t[1]>=2 and max(vals(t,res,f,minnb)+[-1])>=th]
        print(res,f,minnb,th,'no_merge fire(multi)',nm,'(single)',nm1,'merge multi fire',len(mm))
