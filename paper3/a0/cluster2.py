import numpy as np, sys, itertools, functools
from scipy.linalg import eig
import cluster as CL
def nb(f):
    i,j,s=f
    return [(i,j,1),(i-1,j,1),(i,j-1,1)] if s==0 else [(i,j,0),(i+1,j,0),(i,j+1,0)]
def canon(cl):
    mi=min(c[0] for c in cl); mj=min(c[1] for c in cl)
    return tuple(sorted((a-mi,b-mj,s) for a,b,s in cl))
def perim(cl): S=set(cl); return sum(1 for f in cl for g in nb(f) if g not in S)
def minshapes(nmax):
    seen={1:{canon([(0,0,0)]),canon([(0,0,1)])}}
    for k in range(2,nmax+1):
        nxt=set()
        for cl in seen[k-1]:
            S=set(cl)
            for f in cl:
                for g in nb(f):
                    if g not in S: nxt.add(canon(list(S|{g})))
        # keep only near-minimal perimeter to limit growth
        Pm=min(perim(c) for c in nxt); seen[k]={c for c in nxt if perim(c)<=Pm+1}
    return seen
class Lat:
    def __init__(s,W,x,eps):
        s.W=W; s.x=x; s.F3=CL.build_F(eps); Fn=s.F3[0]
        T=CL.rowg(W,x,[Fn]*W,[Fn]*W); ev,vl,vr=eig(T,left=True); j=np.argmax(ev.real)
        s.lam=ev[j].real; s.u=np.abs(vl[:,j].real); s.v=np.abs(vr[:,j].real)
    def dG(s,shape):
        W=s.W; Fn,Fc,Fw=s.F3
        C=set((j,(i+1)%W,'u' if t==0 else 'd') for i,j,t in shape)
        if max(i for i,j,t in shape)>W-3: return None
        N=set(g for f in C for g in CL.nbrs(f,W))-C
        rows=sorted(set(f[0] for f in C|N)); M=None
        for k in range(rows[0],rows[-1]+1):
            up=[Fn]*W; dn=[Fn]*W
            for (kk,i,t) in C|N:
                if kk!=k: continue
                tab=Fc if (kk,i,t) in C else Fw
                if t=='u': up=up[:]; up[i]=tab
                else: dn=dn[:]; dn[i]=tab
            R=CL.rowg(W,s.x,up,dn); M=R if M is None else M@R
        K=rows[-1]-rows[0]+1
        return -np.log((s.u@M@s.v)/(s.lam**K*(s.u@s.v)))
if __name__=="__main__":
    W=int(sys.argv[1]); D=float(sys.argv[2]); eps=float(sys.argv[3]); nmax=int(sys.argv[4])
    L=Lat(W,D/3,eps); S=minshapes(nmax); rows=[]
    for n in range(1,nmax+1):
        best=None
        for sh in sorted(S[n],key=perim)[:6]:
            g=L.dG(sh)
            if g is None: continue
            if best is None or g<best[0]: best=(g,perim(sh))
        if best: rows.append((n,best[1],best[0])); print(n,best[1],round(best[0],2),flush=True)
    np.save(f"clu_{D}_{eps}.npy",np.array(rows))
