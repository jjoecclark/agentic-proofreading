import sys, json, time, tempfile, pathlib
sys.path.insert(0,'/work/harness'); sys.path.insert(0,'/work')
import anthropic, harness
from world_client import WorldClient
toks=json.load(open('/work/world_tokens.json'))
class L:
    def remaining_s(self): return 1500
for tid in sys.argv[1:]:
    s=json.load(open(f'/work/tasks/{tid}.json')); t0=time.time()
    d=harness.run(s,WorldClient(token=toks[tid]),anthropic.Anthropic(),pathlib.Path(tempfile.mkdtemp()),L())
    print(tid, round(time.time()-t0), json.dumps(d)[:300])
