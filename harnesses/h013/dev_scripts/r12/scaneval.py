import sys; sys.path.insert(0,'.'); sys.path.insert(0,'/work/harness')
from common import *; from probe import *
import splitwin as SW, bridgedet as BD, anthropic
from place2 import fine_of
from concurrent.futures import ThreadPoolExecutor
cl = anthropic.Anthropic()
gt = json.load(open('/work/harness/data/split_gt_r12.json'))
def run(t):
    d = load(t); G = d['G']; pos = d['pos']
    gb = SW.global_balanced(G); u, w_ = gb[0], gb[1]
    pu, _ = SW.side_walk(G, u, w_); pv, _ = SW.side_walk(G, w_, u)
    q, info = BD.scan_pick(cl, d['v'], d['f'], G, pos, list(reversed(pu)) + list(pv), u, w_, lambda m: None)
    F = fine_of(t); s0 = float(F['arc'][int(np.argmin(np.linalg.norm(F['fine'] - q, axis=1)))])
    w = world(t)
    a = snap(t, SW.at(F['fine'], F['arc'], s0 - 2000), w); b = snap(t, SW.at(F['fine'], F['arc'], s0 + 2000), w)
    return t, (a, b, info, (float(np.linalg.norm(q - gt[t]['c'])) / 1000 if t in gt else -1.0))
ts = sys.argv[1].split(',')
with ThreadPoolExecutor(4) as ex: Q = dict(ex.map(run, ts))
json.dump({t: [q[0], q[1], q[2], q[3]] for t, q in Q.items()}, open(f'{C}/scaneval.json', 'w'))
R = result(submit({t: ([q[0]], [q[1]]) for t, q in Q.items() if q[0] and q[1]}))
for t in ts: print(t, 'dGT %.1f' % Q[t][3], Q[t][2], R.get(t))
print('hits', sum(R[t][0] for t in R), '/', len(ts))
