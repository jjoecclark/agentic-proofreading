from common import *
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
def frags(v, f):
    n = len(v)
    A = sp.coo_matrix((np.ones(len(f) * 3), (np.r_[f[:, 0], f[:, 1], f[:, 2]], np.r_[f[:, 1], f[:, 2], f[:, 0]])), shape=(n, n))
    k, lab = connected_components(A, directed=False)
    return k, lab
if __name__ == '__main__':
    import sys
    from scipy.spatial import cKDTree
    for t in sys.argv[1:]:
        d = load(t, mesh=True); k, lab = frags(d['v'], d['f'])
        cnt = np.bincount(lab); cen = np.array([d['v'][lab == i].mean(0) for i in range(k)]) if k < 5000 else None
        kd = cKDTree(d['pos']); dd, ii = kd.query(cen)
        print(t, 'l2', len(d['ids']), 'frags', k, 'approx', d['approx'].sum(), 'match<50nm', (dd < 50).sum(), 'unique', len(set(ii[dd < 50])))
