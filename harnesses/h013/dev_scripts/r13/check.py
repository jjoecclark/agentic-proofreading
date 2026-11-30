from feat import *; from cands2 import top_cands; import cand
for t in ['t_028595c7','t_93c3dd16','t_d488c805']:
    d=load(t); G=graph(d); a=top_cands(G,d['pos']); b=cand.bridge_cands(G,d['pos'])[:5]
    print([x[0] for x in a],[x[0] for x in b])
