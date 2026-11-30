"""python emview.py task x y z [half_nm] [res] -> /work/.tmp/r12/view_<task>.png : EM sections with root outline."""
import sys; sys.path.insert(0,'.')
from common import *
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
def tile(w, rootid, c, half, res, dz):
    cc = np.asarray(c, float) + [0, 0, dz]
    box = [[cc[0]-half, cc[1]-half, cc[2]], [cc[0]+half, cc[1]+half, cc[2]+40]]
    E = w.em(box, (res, res, 40)).data_zyx[0].astype(float)
    S = w.segmentation(box, (16, 16, 40)).data_zyx[0]
    m = (S == np.uint64(rootid))
    f = res / 16.0
    m = ndi.zoom(m.astype(np.uint8), (E.shape[0]/m.shape[0], E.shape[1]/m.shape[1]), order=0).astype(bool)
    rgb = np.stack([E]*3, -1)
    edge = m & ~ndi.binary_erosion(m, iterations=1)
    rgb[m] = rgb[m]*0.8 + np.array([255, 255, 0])*0.2
    rgb[edge] = [255, 220, 0]
    h, wd = m.shape; cy, cx = h//2, wd//2
    rgb[cy, cx-8:cx-3] = [0,255,0]; rgb[cy, cx+4:cx+9] = [0,255,0]
    rgb[cy-8:cy-3, cx] = [0,255,0]; rgb[cy+4:cy+9, cx] = [0,255,0]
    return Image.fromarray(np.clip(rgb,0,255).astype(np.uint8))
def sheet(t, c, half=2000, res=8, dzs=(-400,-200,0,200,400)):
    w = world(t); r = load(t)['root']
    ts = [tile(w, r, c, half, res, dz) for dz in dzs]
    W = Image.new('RGB', (sum(x.width for x in ts) + 6*len(ts), ts[0].height), 'white'); x = 0
    for im in ts: W.paste(im, (x, 0)); x += im.width + 6
    return W
if __name__ == '__main__':
    t = sys.argv[1]; c = [float(x) for x in sys.argv[2:5]]
    half = float(sys.argv[5]) if len(sys.argv) > 5 else 2000; res = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    sheet(t, c, half, res).save(f'{C}/view_{t}.png'); print('ok')
