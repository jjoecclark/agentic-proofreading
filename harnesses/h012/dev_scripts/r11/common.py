import sys, json, pickle, os
sys.path.insert(0, '/work/harness'); sys.path.insert(0, '/work')
import numpy as np
from world_client import WorldClient
TOK = json.load(open('/work/world_tokens.json'))
def task(t):
    s = json.load(open(f'/work/tasks/{t}.json'))
    segs = [x for l in s['neuroglancer']['layers'] if l.get('type') == 'segmentation' for x in l.get('segments', [])]
    return s, segs, WorldClient(token=TOK[t])
def cache(name, fn):
    p = f'/work/.tmp/r11/cache/{name}.pkl'
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p):
        return pickle.load(open(p, 'rb'))
    r = fn(); pickle.dump(r, open(p, 'wb')); return r
