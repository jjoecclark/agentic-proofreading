import json, glob, sys, numpy as np
mode = sys.argv[1]; out = {}
pat = sys.argv[2] if len(sys.argv) > 2 else 'grid_t_*[0-9a-f].json'
wrap = sys.argv[3] if len(sys.argv) > 3 else ''
for fn in sorted(glob.glob(pat)):
    d = json.load(open(fn)); ss = np.array(d['ss']); sc = np.zeros(len(ss))
    for j in d['res']:
        if not j: continue
        for k, w in (('best', 3), ('second', 2), ('third', 1)):
            try:
                x = int(j.get(k) or 0)
                if 1 <= x <= len(ss): sc[x-1] += w
            except Exception: pass
    k = int(np.argmax(sc)); nb = [i for i in (k-1, k+1) if 0 <= i < len(ss)]; n = max(nb, key=lambda i: sc[i])
    interp = (sc[k]*ss[k] + sc[n]*ss[n]) / (sc[k] + sc[n])
    s = {'grid': ss[k], 'interp': interp, 'bridge': d['sb'],
         'snap3': d['sb'] if abs(interp - d['sb']) <= 3000 else interp}[mode]
    s = float(s)
    if wrap:
        m = wrap.split(',')
        out[d['t']] = [m[0], s] + m[1:]
    else:
        out[d['t']] = s
json.dump(out, open('/work/harness/data/dev_points.json', 'w'), indent=0)
print(out)
