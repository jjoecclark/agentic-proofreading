from concurrent.futures import ThreadPoolExecutor
from common import *
ts = [t for t in tasks('split') + tasks('no_split') if len(load(t)['ids']) >= 251]
print(len(ts))
def f(t):
    try:
        d = load(t, mesh=True); return t, len(d['v'])
    except Exception as e: return t, repr(e)
with ThreadPoolExecutor(12) as ex:
    for t, n in ex.map(f, ts): print(t, LAB[t], n, flush=True)
