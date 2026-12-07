import numpy as np, sys, cluster2 as C2
def walls(sh): S=set(sh); return len(set(g for f in sh for g in C2.nb(f))-S)
W=7; D=float(sys.argv[1]); eps=float(sys.argv[2]); nmax=int(sys.argv[3])
L=C2.Lat(W,D/3,eps); S=C2.minshapes(nmax); out=[]
for n in range(1,nmax+1):
    for sh in sorted(S[n],key=lambda s:(walls(s),C2.perim(s)))[:3]:
        g=L.dG(sh)
        if g is None: continue
        out.append((n,C2.perim(sh),walls(sh),g)); print(n,C2.perim(sh),walls(sh),round(g,2),flush=True)
np.save(f"clw_{D}_{eps}.npy",np.array(out))
