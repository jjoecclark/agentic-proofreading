import pickle, json, probe
from collections import Counter
res = pickle.load(open('/work/.tmp/r13/arms.pkl', 'rb'))
rids = {}
for i in range(15):
    dec = {}
    for t, o in res.items():
        if i < len(o['parts']):
            A, B = o['parts'][i]
            s = [o['pts'][j] for j in A]; k = [o['pts'][j] for j in B]
            if any(x is None for x in s + k): continue
            dec[t] = (s, k)
    if dec: rids[i] = probe.submit(dec)
print(rids, flush=True)
out = {}
for i, rid in rids.items():
    for t, v in probe.result(rid).items(): out.setdefault(t, {})[i] = v
pickle.dump(out, open('/work/.tmp/r13/arms_res.pkl', 'wb'))
for t, o in sorted(out.items()):
    print(t, res[t]['sizes'], {i: (v[1] if not v[0] else 'HIT') for i, v in o.items()})
