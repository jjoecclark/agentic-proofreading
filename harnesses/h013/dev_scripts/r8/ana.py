import json,sys,os,glob
req=sys.argv[1]; lab=dict(l.split() for l in open('/work/harness/data/train_labels.txt'))
rows=[]
for d in sorted(glob.glob(f'/probe/results/{req}/t_*')):
    t=os.path.basename(d)
    try: sc=json.load(open(f'{d}/score.json'))
    except Exception: sc={}
    try:
        dec=json.load(open(f'{d}/decision.json')); n=json.loads(dec.get('notes','{}'))
    except Exception: dec={}; n={}
    rows.append((lab[t],n.get('conf',-1),t,sc.get('hit'),sc.get('miss_reason'),n.get('llm'),n.get('cand'),n.get('n_l2'),sc.get('usd')))
rows.sort(key=lambda r:(r[0],-r[1] if r[1] is not None else 0))
for r in rows: print(*r)
