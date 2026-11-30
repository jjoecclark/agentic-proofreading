import sys,json; sys.path.insert(0,'/work/harness/dev_scripts/r9')
from setup import *
import numpy as np
runs=['121854_89cb1f','122109_e3c5e8','122433_dcf7e4']
for t in [l.strip() for l in open('/work/harness/data/split_window_ok_r8.txt')][:17]:
    d=load(t); W=window(d); fine=W['fine']; arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(fine,axis=0),axis=1))]
    sb=arc[np.argmin(np.linalg.norm(fine-W['c'],axis=1))]
    row=[]
    for r in runs:
        n=json.loads(json.load(open(f'/probe/results/{r}/{t}/decision.json'))['notes'])
        res={x['task_id']:x for x in json.load(open(f'/probe/results/{r}/result.json'))['tasks']}[t]
        s=n.get('ref_s',n.get('grid_s'))
        row.append(f"{round((s-sb)/1000,1):+}{'H' if res['hit'] else ('f' if res['miss_reason']=='too_far' else '.')}")
    print(t, round(sb), round(arc[-1]), row)
