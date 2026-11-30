import sys, json, pickle, itertools
sys.path.insert(0, '/work/harness')
from concurrent.futures import ThreadPoolExecutor
from feat import *
import geom
def arm_list(G, pos, kd, p, r=1500, minsz=10):
    ball = set(kd.query_ball_point(p, r))
    if not ball: ball = {kd.query(p)[1]}
    H = G.subgraph([n for n in G if n not in ball])
    adj = set(m for n in ball for m in G[n] if m not in ball)
    arms = []
    for c in nx.connected_components(H):
        if not (c & adj) or len(c) < minsz: continue
        bd = [n for n in c & adj]
        e = min(bd, key=lambda n: np.linalg.norm(pos[n] - p))
        arms.append({'n': len(c), 'end': e, 'nodes': c})
    arms.sort(key=lambda a: -a['n'])
    return arms
def parts(k):
    # bipartitions of range(k), arm 0 always in group A
    out = []
    for mask in range(1, 2 ** (k - 1)):
        B = [i for i in range(1, k) if mask >> (i - 1) & 1]
        A = [0] + [i for i in range(1, k) if not mask >> (i - 1) & 1]
        out.append((A, B))
    return out
def one(t):
    d = load(t); G = graph(d); pos = d['pos']; kd = cKDTree(pos); c = np.array(GT[t]['c'])
    arms = arm_list(G, pos, kd, c)[:5]
    if len(arms) < 2: return t, None
    w = world(t); r = d['root']
    pts = [geom.snap_to_segment(w, r, pos[a['end']]) for a in arms]
    return t, {'sizes': [a['n'] for a in arms], 'pts': pts, 'parts': parts(len(arms))}
if __name__ == '__main__':
  ts = [t for t in tasks('split') if t in GT]
  res = {}
  with ThreadPoolExecutor(8) as ex:
      for t, o in ex.map(one, ts):
          if o is None: print(t, None); continue
          res[t] = o; print(t, o['sizes'], len(o['parts']), flush=True)
  pickle.dump(res, open('/work/.tmp/r13/arms.pkl', 'wb'))
