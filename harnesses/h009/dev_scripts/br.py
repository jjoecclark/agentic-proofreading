import numpy as np, networkx as nx, sys
sys.path.insert(0,'/work/harness')
from split_heur import bridge_splits
labels=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
for kind in ['split','no_split']:
    rows=[]
    for t,k in labels.items():
        if k!=kind: continue
        d=np.load(f'/work/.tmp/l2/{t}.npz')
        G=nx.Graph(); G.add_nodes_from(d['ids0'].tolist()); G.add_edges_from(d['edges0'].tolist())
        n=G.number_of_nodes(); ncc=nx.number_connected_components(G)
        bs=bridge_splits(G)
        mins=sorted([min(s,m-s) for _,_,s,m in bs],reverse=True)
        c100=sum(1 for x in mins if x>=100); c50=sum(1 for x in mins if x>=50)
        cyc=G.number_of_edges()-n+ncc
        rows.append((n,ncc,cyc,mins[:3],c50,c100))
    print(kind)
    for r in sorted(rows): print(' ',r)
