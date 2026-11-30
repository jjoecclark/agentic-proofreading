"""Submit a dev-hook probe: decisions {task: (src_pts, sink_pts)} -> request id; read results."""
import json, os, subprocess, time, re
H = '/work/harness/data/dev_decisions.json'
def submit(dec):
    d = {t: {"decision_version": "1", "action": "split",
             "sources_nm_xyz": [[float(x) for x in p] for p in s],
             "sinks_nm_xyz": [[float(x) for x in p] for p in k]} for t, (s, k) in dec.items()}
    json.dump(d, open(H, 'w'))
    out = subprocess.run(['score_train'] + sorted(d), capture_output=True, text=True,
                         env=dict(os.environ, SCORE_TRAIN_TIMEOUT_S='0')).stdout
    os.remove(H)
    return re.search(r'request (\S+)', out).group(1)
def result(rid, wait=True):
    p = f'/probe/results/{rid}/result.json'
    while not os.path.exists(p):
        if not wait: return None
        time.sleep(5)
    r = json.load(open(p))
    return {t['task_id']: (t['hit'], t.get('miss_reason')) for t in r['tasks']}
def sep(res):  # True = separated by the true cut
    h, m = res
    if h or m == 'too_far': return True
    if m == 'sides_not_separated': return False
    return None
