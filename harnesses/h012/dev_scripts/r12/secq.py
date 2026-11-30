"""Section quality profile around points: per z-section sharpness in a 4x4 um box (16nm)."""
import sys; sys.path.insert(0,'.')
from common import *
from scipy import ndimage as ndi
def prof(w, c, half=2000, nz=12, res=16):
    c = np.asarray(c, float)
    box = [[c[0]-half, c[1]-half, c[2]-nz*40], [c[0]+half, c[1]+half, c[2]+(nz+1)*40]]
    E = w.em(box, (res, res, 40)).data_zyx.astype(float)
    out = []
    for s in E:
        if s.max() == 0: out.append((0, 0, 0)); continue
        lap = ndi.laplace(ndi.gaussian_filter(s, 1)); 
        out.append((float(lap.std()), float(s.std()), float((s < 40).mean())))
    return np.array(out)
if __name__ == '__main__':
    import random
    from concurrent.futures import ThreadPoolExecutor
    gt = json.load(open('/work/harness/data/split_gt_r12.json'))
    jobs = []
    for t, g in gt.items():
        if not g['verified']: continue
        d = load(t); rng = random.Random(t)
        jobs.append((t, 'gt', g['c']))
        for k in range(3): jobs.append((t, 'rand', list(d['pos'][rng.randrange(len(d['pos']))])))
    def f(j):
        try: return j, prof(world(j[0]), j[2]).tolist()
        except Exception as e: return j, None
    with ThreadPoolExecutor(8) as ex: R = list(ex.map(f, jobs))
    json.dump([(j[0], j[1], j[2], p) for j, p in R], open(f'{C}/secq.json', 'w'))
