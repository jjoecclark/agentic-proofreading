import pickle, sys, json, time
import probe
res = pickle.load(open('/work/.tmp/r13/place.pkl', 'rb'))
rids = {}
for key in sys.argv[1:]:
    dec = {t: ([o[key][0]], [o[key][1]]) for t, o in res.items() if key in o and o[key][0] is not None and o[key][1] is not None}
    rids[key] = probe.submit(dec); print(key, rids[key], len(dec), flush=True)
json.dump(rids, open('/work/.tmp/r13/rids_place.json', 'w'))
for key, rid in rids.items():
    r = probe.result(rid)
    print(key, 'hits', sum(1 for v in r.values() if v[0]), sorted(t for t, v in r.items() if v[0]))
    from collections import Counter; print('  ', Counter(v[1] for v in r.values()))
