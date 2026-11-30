import sys
sys.path.insert(0, '/work/past_harnesses/h012')
from PIL import Image
import splitllm as S
from common import *
def view(t, c, half=4000, out=None, mark=None):
    d = load(t, mesh=True); v, f = d['v'], d['f']
    c = np.asarray(c, float); lo, hi = c - half, c + half
    pts, nrm, _ = S.surface_samples(v, f, lo, hi, step_nm=20)
    ims = [S.shaded_image(pts, nrm, ax, lo, hi, size=500, marks=[(c, "", (0, 170, 0))]) for ax in ((0, 1), (0, 2), (1, 2))]
    W = Image.new('RGB', (1500, 500), 'white')
    for i, im in enumerate(ims): W.paste(im, (500 * i, 0))
    W.save(out or f'/work/.tmp/r13/mv_{t}.png')
if __name__ == '__main__':
    for t in sys.argv[1:]: view(t, GT[t]['c'])
