import sys; sys.path.insert(0,'.')
from common import *
import splitllm as S
from PIL import Image
def view(t, c, half=8000, marks=()):
    d = load(t); v, f = d['v'], d['f']; c = np.asarray(c, float)
    lo, hi = c - half, c + half
    pts, nrm = S.surface_samples(v, f, lo, hi, 40.0)[:2]
    ims = [S.shaded_image(pts, nrm, ax, lo, hi, size=600, marks=[(c, 'GT', (255,0,0))] + list(marks)) for ax in ((0, 1), (0, 2), (1, 2))]
    W = Image.new('RGB', (1820, 600), 'white')
    for i, im in enumerate(ims): W.paste(im, (i * 610, 0))
    return W
if __name__ == '__main__':
    t = sys.argv[1]; gt = json.load(open('/work/harness/data/split_gt_r12.json'))
    view(t, gt[t]['c'], float(sys.argv[2]) if len(sys.argv) > 2 else 8000).save(f'{C}/mesh_{t}.png')
