import json,sys
runs=sys.argv[1].split(','); tasks=sys.argv[2:]
res={r:{x['task_id']:x for x in (json.load(open(f'/probe/results/{r}/result.json')).get('tasks') or [])} for r in runs}
for t in tasks:
    for r in runs:
        try:
            d=json.load(open(f'/probe/results/{r}/{t}/decision.json')); n=json.loads(d.get('notes','{}'))
        except Exception as e: n={}
        s=res[r].get(t,{})
        print(t,r[:6],s.get('hit'),s.get('miss_reason'),n.get('conf'),n.get('grid_n'),n.get('grid_k'),n.get('grid_s'),n.get("grid_votes"),n.get("ref_s"),n.get("ref_votes"))
