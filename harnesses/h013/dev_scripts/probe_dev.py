"""DEV ONLY: partition-level probes (wide-spaced sources/sinks) for measuring candidate cuts."""
import json
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
import geom


def side_points(G, pos, u, v, dists=(15000.0, 30000.0)):
    H = G.copy()
    H.remove_edge(u, v)
    out = []
    for a in (u, v):
        comp = nx.node_connected_component(H, a)
        sub = H.subgraph(comp)
        dd = nx.single_source_dijkstra_path_length(sub, a, weight="w")
        far = max(dd, key=dd.get)
        p = nx.shortest_path(sub, a, far, weight="w")
        pts = []
        for D in dists:
            k = min(range(len(p)), key=lambda i: abs(dd[p[i]] - D))
            pts.append(p[k])
        pts.append(far)
        out.append(sorted(set(pts), key=pts.index))
    return out


def probe(world, root, G, pos, u, v, info):
    vv = geom.mesh_vertices(world, root)
    tv = cKDTree(vv)
    sa, sb = side_points(G, pos, u, v)
    def pts(ns):
        r = []
        for n in ns:
            q = geom.snap_to_segment(world, root, vv[tv.query(pos[n])[1]])
            if q is not None:
                r.append([float(x) for x in q])
        return r
    S, K = pts(sa), pts(sb)
    if not S or not K:
        return None
    return {"decision_version": "1", "action": "split", "sources_nm_xyz": S, "sinks_nm_xyz": K,
            "notes": json.dumps(info)}


def balanced_bridge(G):
    H = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    n = H.number_of_nodes()
    best, bv = None, -1
    # subtree sizes via a DFS tree is faster, but n is small enough for the dev probe
    for u, v in nx.bridges(H):
        H.remove_edge(u, v)
        s = len(nx.node_connected_component(H, u))
        H.add_edge(u, v)
        m = min(s, n - s)
        if m > bv:
            bv, best = m, (u, v)
    return best, bv, n
