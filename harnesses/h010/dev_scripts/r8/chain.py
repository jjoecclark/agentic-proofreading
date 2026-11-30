import sys,numpy as np,networkx as nx
sys.path.insert(0,'/work/.tmp/dev')
from xc import graph, lab
def bridge_sizes(H, root_node):
    """for each bridge (u,v) return size of side containing v when rooted at root_node (DFS tree)."""
    br=list(nx.bridges(H)); n=H.number_of_nodes()
    T=nx.dfs_tree(H,root_node); order=list(nx.dfs_postorder_nodes(T,root_node))
    sz={}
    for x in order: sz[x]=1+sum(sz[c] for c in T.successors(x))
    out={}
    for u,v in br:
        if T.has_edge(u,v): out[(u,v)]=sz[v]
        elif T.has_edge(v,u): out[(v,u)]=sz[u]
    return out,n
def analyze(t):
    G,pos,d=graph(t)
    H=G.subgraph(max(nx.connected_components(G),key=len)).copy()
    r=next(iter(H.nodes)); bs,n=bridge_sizes(H,r)
    (u,v),s=max(bs.items(),key=lambda kv:min(kv[1],n-kv[1]))
    m=min(s,n-s)
    # chain: walk from v away from u while degree==2 ; and from u away from v
    def walk(a,b):
        L=0; prev,cur=a,b; nodes=[cur]
        while H.degree(cur)==2:
            nxt=[x for x in H.neighbors(cur) if x!=prev][0]
            L+=np.linalg.norm(pos[nxt]-pos[cur]); prev,cur=cur,nxt; nodes.append(cur)
        return L,cur
    L1,e1=walk(u,v); L2,e2=walk(v,u)
    return n,m,L1+L2+np.linalg.norm(pos[u]-pos[v]),H.degree(e1),H.degree(e2)
if __name__=='__main__':
    tf=set(open('gb_tf.txt').read().split())
    for t,k in lab.items():
        if k not in('split','no_split'): continue
        n,m,L,d1,d2=analyze(t)
        tag='TF' if t in tf else ''
        print(t,k,n,m,round(m/n,3),round(L/1000,1),d1,d2,tag,flush=True)
