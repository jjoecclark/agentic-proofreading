import sys
from common import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
t = sys.argv[1]
d = cache(t, None)
v = d['v']; 
blobs = sorted(d['blobs'], key=lambda b:-b['r'])
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
sub = v[::max(1, len(v)//150000)]
for a, (i, j, nm) in zip(ax, [(0, 1, 'xy'), (0, 2, 'xz')]):
    a.scatter(sub[:, i]/1000, sub[:, j]/1000, s=0.2, c='k', alpha=0.3)
    for k, b in enumerate(blobs):
        a.scatter(b['p'][i]/1000, b['p'][j]/1000, s=200, facecolors='none', edgecolors='r')
        a.text(b['p'][i]/1000, b['p'][j]/1000, str(k), color='r', fontsize=14)
    extra = [np.array(x) for x in sys.argv[2:]]
    a.set_aspect('equal'); a.set_title(nm); a.invert_yaxis(); a.grid(True)
plt.tight_layout(); plt.savefig(f'{t}_view.png', dpi=70)
