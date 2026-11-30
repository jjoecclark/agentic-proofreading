import numpy as np, glob, os, networkx as nx
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
rows=[]
for f in glob.glob('/work/.tmp/l2/*.npz'):
    tid=os.path.basename(f)[:-4]; d=np.load(f)
    ids=d['ids0']; e=d['edges0']; pos=d['pos0']
    G=nx.Graph(); G.add_nodes_from(ids.tolist()); G.add_edges_from(e.tolist())
    deg=np.array([G.degree(n) for n in G.nodes])
    ncomp=nx.number_connected_components(G)
    cyc=G.number_of_edges()-G.number_of_nodes()+ncomp
    ext=np.linalg.norm(pos.max(0)-pos.min(0))
    rows.append((labels[tid],len(ids),cyc/len(ids),(deg>=4).mean(),(deg==1).mean(),ext/1000,ncomp))
import collections
for k in ['split','no_split']:
    a=np.array([r[1:] for r in rows if r[0]==k],float)
    print(k)
    for j,n in enumerate(['n','cyc/n','deg4','leaf','extent_um','ncomp']):
        print('  ',n,np.percentile(a[:,j],[10,25,50,75,90]).round(3))
