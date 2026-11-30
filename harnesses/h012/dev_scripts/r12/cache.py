import sys; sys.path.insert(0,'.')
from common import *
from concurrent.futures import ThreadPoolExecutor
ts = tasks(sys.argv[1])
def f(t):
    try: d = load(t); return t, d['n']
    except Exception as e: return t, repr(e)[:100]
with ThreadPoolExecutor(8) as ex:
    for r in ex.map(f, ts): print(*r, flush=True)
