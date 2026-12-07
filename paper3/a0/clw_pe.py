# exact closed-cluster free energies at D_c = 6e on the current lattice (P3 once per edge: lone weight x)
import numpy as np, sys, time
import cluster as CL
def rowg_pe(W,x,up,dn):
    w=np.array([1.0,x,x*x]); G=None
    for i in range(W):
        A=np.einsum('l,r,blr,trm->btlm',w,w,up[i],dn[i])*w[None,:,None,None]
        G=A if G is None else np.einsum('BTam,btmn->BbTtan',G,A).reshape(G.shape[0]*3,G.shape[1]*3,3,3)
    return np.einsum('btaa->bt',G)
CL.rowg=rowg_pe
import cluster2 as C2
C2.CL.rowg=rowg_pe
def walls(sh): S=set(sh); return len(set(g for f in sh for g in C2.nb(f))-S)
W=int(sys.argv[1]); eps=float(sys.argv[2]); nmax=int(sys.argv[3]); D=6*np.e
t0=time.time(); L=C2.Lat(W,D/3,eps); S=C2.minshapes(nmax); out=[]
for n in range(1,nmax+1):
    for sh in sorted(S[n],key=lambda s:(walls(s),C2.perim(s)))[:2]:
        g=L.dG(sh)
        if g is None: continue
        out.append((n,C2.perim(sh),walls(sh),g))
    print(n, round(min(o[3] for o in out if o[0]==n),2) if any(o[0]==n for o in out) else None, f'{time.time()-t0:.0f}s', flush=True)
np.save(f"clwpe_W{W}_{eps}.npy",np.array(out))
