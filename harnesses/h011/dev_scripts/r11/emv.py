import sys
from common import *
from PIL import Image
from scipy import ndimage as ndi
t = sys.argv[1]; c = np.array([float(x) for x in sys.argv[2].split(',')]); half = float(sys.argv[3]) if len(sys.argv) > 3 else 2500
s, segs, w = task(t); root = np.uint64(int(segs[0]))
tiles = []
for dz in (-240, -120, 0, 120, 240):
    cc = c + [0, 0, dz]
    box = [[cc[0]-half, cc[1]-half, cc[2]], [cc[0]+half, cc[1]+half, cc[2]+40]]
    em = w.em(box, (8, 8, 40)).data_zyx[0]
    if em.max() == 0: em = np.zeros_like(em)
    sg = w.segmentation(box, (16, 16, 40)).data_zyx[0] == root
    sg = np.kron(sg, np.ones((2, 2), bool))[:em.shape[0], :em.shape[1]]
    edge = sg & ~ndi.binary_erosion(sg, iterations=2)
    rgb = np.stack([em]*3, -1).astype(float)
    rgb[sg] = rgb[sg]*0.75 + np.array([255, 0, 0])*0.25
    rgb[edge] = [255, 255, 0]
    tiles.append(rgb.astype(np.uint8))
im = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[2:], 1)], 0) if False else np.concatenate(tiles, 1)
Image.fromarray(im).save(f'{t}_em.png')
print(im.shape)
