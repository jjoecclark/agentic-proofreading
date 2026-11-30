import sys
from concurrent.futures import ThreadPoolExecutor
from common import *
ts = tasks('split') + tasks('no_split')
def f(t):
    try:
        d = load(t, mesh=False); return t, len(d['ids'])
    except Exception as e: return t, repr(e)
with ThreadPoolExecutor(16) as ex:
    for t, n in ex.map(f, ts): print(t, LAB[t], n, flush=True)
