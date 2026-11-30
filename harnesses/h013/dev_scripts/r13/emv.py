import sys
from PIL import Image
from common import *
from skimage.segmentation import find_boundaries
def view(t, c, half=2500, dz=(-4,-2,0,2,4), res=8, out=None):
    w = world(t); r = np.uint64(int(root(t)[0]))
    c = np.asarray(c, float); h = np.array([half, half, 0])
    tiles = []
    for k in dz:
        cc = c + [0, 0, 40 * k]; box = [(cc - h).tolist(), (cc + h + [0, 0, 1]).tolist()]
        em = w.em(box, (res, res, 40)).data_zyx[0]
        if em.max() == 0: em = w.em(box, (8, 8, 40)).data_zyx[0]
        sg = w.segmentation(box, (16, 16, 40)).data_zyx[0]
        m = (sg == r)
        m = np.kron(m, np.ones((16 // res, 16 // res), bool))[:em.shape[0], :em.shape[1]]
        rgb = np.stack([em] * 3, -1).astype(float)
        b = find_boundaries(m, mode='inner')
        rgb[m] = rgb[m] * 0.75 + np.array([255, 0, 0]) * 0.25
        rgb[b] = [255, 255, 0]
        tiles.append(Image.fromarray(rgb.astype(np.uint8)).resize((400, 400)))
    W = Image.new('RGB', (400 * len(tiles), 400))
    for i, im in enumerate(tiles): W.paste(im, (400 * i, 0))
    W.save(out or f'/work/.tmp/r13/em_{t}.png')
if __name__ == '__main__':
    t = sys.argv[1]; view(t, GT[t]['c'])
