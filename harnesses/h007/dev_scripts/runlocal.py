"""Run the harness locally on train tasks: python runlocal.py t_... (writes /work/.tmp/runs/<tid>/)."""
import json, sys, pathlib, time
sys.path.insert(0, '/work/harness'); sys.path.insert(0, '/work')
import anthropic
from world_client import WorldClient
import harness
toks = json.load(open('/work/world_tokens.json'))
class L:
    def __init__(s): s.t0 = time.time(); s.wall_s = 1800; s.deadline_unix = s.t0 + 1800
    def remaining_s(s): return s.deadline_unix - time.time()
for tid in sys.argv[1:]:
    wd = pathlib.Path(f'/work/.tmp/runs/{tid}'); wd.mkdir(parents=True, exist_ok=True)
    st = json.load(open(f'/work/tasks/{tid}.json'))
    out = harness.run(st, WorldClient(token=toks[tid]), anthropic.Anthropic(), wd, L())
    json.dump(out, open(wd / 'decision.json', 'w'))
    print(tid, json.dumps(out)[:300])
