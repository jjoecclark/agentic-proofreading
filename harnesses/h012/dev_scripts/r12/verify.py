import sys; sys.path.insert(0,'.')
from common import *; from probe import *
from bs import poly, at, ST
from concurrent.futures import ThreadPoolExecutor
st = json.load(open(ST)); D = float(sys.argv[1])
def mk(t):
    P, arc = poly(t); m = (st[t]['a'] + st[t]['b']) / 2; w = world(t)
    return t, (snap(t, at(P, arc, m - D), w), snap(t, at(P, arc, m + D), w), [float(x) for x in at(P, arc, m)])
with ThreadPoolExecutor(8) as ex: Q = dict(ex.map(mk, st))
rid = submit({t: ([q[0]], [q[1]]) for t, q in Q.items() if q[0] and q[1]})
R = result(rid)
out = {}
for t in sorted(R):
    out[t] = {'c': Q[t][2], 'res': R[t]}
    print(t, R[t])
json.dump(out, open(f'{C}/verify_{int(D)}.json', 'w'))
