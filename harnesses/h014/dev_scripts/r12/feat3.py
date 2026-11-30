import sys; sys.path.insert(0,'.')
from common import *
import networkx as nx, splitwin
gt = json.load(open('/work/harness/data/split_gt_r12.json'))
for t in sorted(gt):
    d = load(t); G = d['G']; pos = d['pos']
    gb = splitwin.global_balanced(G); u, v = gb[0], gb[1]
    c = np.array(gt[t]['c']); du, dv = np.linalg.norm(c-pos[u])/1000, np.linalg.norm(c-pos[v])/1000
    if min(du, dv) > 6: continue
    H = G.copy(); H.remove_edge(u, v)
    su = len(nx.node_connected_component(H, u)); sv = len(nx.node_connected_component(H, v))
    nu = [x for x in G[u] if x != v]; nv = [x for x in G[v] if x != u]
    print(t, gt[t]['verified'], 'closer', 'u' if du < dv else 'v', 'du %.1f dv %.1f' % (du, dv), 'deg', G.degree(u), G.degree(v), 'sizes', su, sv)
