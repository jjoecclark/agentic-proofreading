import sys; sys.path.insert(0,'.')
from common import *
import networkx as nx, splitwin
gt = json.load(open('/work/harness/data/split_gt_r12.json'))
for t in sorted(gt):
    d = load(t); G = d['G']; pos = d['pos']
    gb = splitwin.global_balanced(G); u, v = gb[0], gb[1]
    c = np.array(gt[t]['c']); m = (pos[u] + pos[v]) / 2
    # distance from gt to nearest L2 node on each side of the balanced bridge within 3 hops
    print(t, gt[t]['verified'], 'bal', gb[2], 'd_mid %.1f' % (np.linalg.norm(c - m)/1000), 'd_u %.1f d_v %.1f' % (np.linalg.norm(c-pos[u])/1000, np.linalg.norm(c-pos[v])/1000), 'uv %.1f' % (np.linalg.norm(pos[u]-pos[v])/1000))
