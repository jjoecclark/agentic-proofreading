import sys; sys.path.insert(0,'.')
from common import *
from probe import *
E = json.load(open(f'{C}/ext.json'))
rids = []
for k in range(1, 8):
    rids.append(submit({t: ([e['pts'][0]], [e['pts'][k]]) for t, e in E.items()}))
    print(k, rids[-1], flush=True)
json.dump(rids, open(f'{C}/ext_rids.json', 'w'))
