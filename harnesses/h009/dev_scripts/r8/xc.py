import sys,numpy as np,networkx as nx
lab=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
def graph(t):
    d=np.load(f'/work/.tmp/c/{t}.npz'); pos=d['pos']; ids=[int(x) for x in d['l2']]; ix={n:i for i,n in enumerate(ids)}
    G=nx.Graph(); G.add_nodes_from(range(len(ids)))
    for a,b in d['edges']: i,j=ix[int(a)],ix[int(b)]; G.add_edge(i,j,w=float(np.linalg.norm(pos[i]-pos[j]))+1)
    return G,pos,d
def arms(G,pos,c,reach=8000,min_len=4000):
    """For node c: BFS by branch; return list of (dir unit vector, subtree size within reach)"""
    out=[]
    for nb in G.neighbors(c):
        # walk along this branch: dijkstra from nb avoiding c, until reach
        H=G.copy(); H.remove_node(c)
        dist=nx.single_source_dijkstra_path_length(H,nb,cutoff=reach,weight='w')
        pts=np.array([pos[k] for k in dist]); far=max(np.linalg.norm(pts-pos[c],axis=1))
        if far<min_len: continue
        vec=pts.mean(0)-pos[c]; out.append((vec/np.linalg.norm(vec),len(dist),nb))
    return out
def xcands(G,pos,cos_thr=-0.85):
    res=[]
    for c in G.nodes:
        if G.degree(c)<4: continue
        a=arms(G,pos,c)
        if len(a)<4: continue
        # find two disjoint pairs that are each near-collinear (cos < thr)
        best=None
        n=len(a)
        import itertools
        for p in itertools.combinations(range(n),4):
            for (i,j),(k,l) in (((p[0],p[1]),(p[2],p[3])),((p[0],p[2]),(p[1],p[3])),((p[0],p[3]),(p[1],p[2]))):
                c1=a[i][0]@a[j][0]; c2=a[k][0]@a[l][0]
                if c1<cos_thr and c2<cos_thr:
                    s=max(c1,c2)
                    if best is None or s<best[0]: best=(s,(a[i][2],a[j][2]),(a[k][2],a[l][2]))
        if best: res.append((c,)+best)
    return res
if __name__=='__main__':
    import collections
    ts=[t for t,k in lab.items() if k in('split','no_split')]
    cnt=collections.defaultdict(list)
    for t in ts:
        G,pos,d=graph(t)
        if G.number_of_nodes()<251: continue
        x=xcands(G,pos); cnt[lab[t]].append(len(x)); print(t,lab[t],G.number_of_nodes(),len(x),flush=True)
    for k,v in cnt.items(): print(k,np.bincount(np.minimum(v,5)))
