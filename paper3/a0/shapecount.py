# Count fixed polyiamond clusters by wall number near the minimum, for the Route A shape sum.
import numpy as np, sys, time, pickle
from cluster2 import nb, canon
def walls(cl): S=set(cl); return len(set(g for f in cl for g in nb(f))-S)
N=int(sys.argv[1]); tol=int(sys.argv[2])
cur={canon([(0,0,0)]),canon([(0,0,1)])}; res={1:{3:2}}
t0=time.time()
for k in range(2,N+1):
    nxt={}
    for cl in cur:
        S=set(cl)
        for f in cl:
            for g in nb(f):
                if g not in S:
                    c=canon(list(S|{g}))
                    if c not in nxt: nxt[c]=walls(c)
    wm=min(nxt.values())
    cnt={}
    for c,w in nxt.items(): cnt[w]=cnt.get(w,0)+1
    res[k]={w:cnt[w] for w in sorted(cnt) if w<=wm+tol}
    cur={c for c,w in nxt.items() if w<=wm+tol}
    print(k,wm,{w-wm:cnt[w] for w in sorted(cnt) if w<=wm+tol},f'{time.time()-t0:.0f}s',flush=True)
pickle.dump(res,open(f'shapecount_{N}_{tol}.pkl','wb'))
