import json,sys,numpy as np
sys.path.insert(0,'/work')
from world_client import WorldClient
from PIL import Image
from scipy import ndimage as ndi
toks=json.load(open('/work/world_tokens.json'))
def render(w,root,p,half=4000,dzs=(-25,-12,0,12,25),res=16,out='em.png'):
    p=np.asarray(p,float); tiles=[]
    for dz in dzs:
        c=p+[0,0,dz*40]
        box=[[c[0]-half,c[1]-half,c[2]],[c[0]+half,c[1]+half,c[2]+40]]
        e=w.em(box,(res,res,40)).data_zyx[0].astype(float); s=w.segmentation(box,(16,16,40)).data_zyx[0]
        m=s==np.uint64(root)
        edge=m & ~ndi.binary_erosion(m,iterations=1)
        rgb=np.stack([e,e,e],-1); rgb[m]=rgb[m]*0.7+np.array([70,0,0]); rgb[edge]=[255,40,40]
        h=rgb.shape[0]; rgb[h//2-1:h//2+1, :8]=[0,255,0]
        tiles.append(np.clip(rgb,0,255).astype(np.uint8))
    Image.fromarray(np.concatenate(tiles,1)).save(out)
if __name__=='__main__':
    t=sys.argv[1]; p=[float(x) for x in sys.argv[2:5]]
    d=np.load(f'/work/.tmp/c/{t}.npz'); w=WorldClient(token=toks[t])
    render(w,int(d['root']),p,out=sys.argv[5] if len(sys.argv)>5 else f'em2_{t}.png')
