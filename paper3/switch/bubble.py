"""Open bubble in closed plate: exact strip contraction applied column by column (no row matrices).
Background faces forced closed (RRR), so the boundary vector is the all-R state; bubble = open core plus its wall
layer (site perimeter), forced not closed; partial faces cost e^-eps; P3 once per edge (lone weight x)."""
import numpy as np, sys, time, pickle
import os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','a0'))
import cluster as CL, cluster2 as C2
def walls(sh): S=set(sh); return len(set(g for f in sh for g in C2.nb(f))-S)
def wallset(sh): S=set(sh); return set(g for f in sh for g in C2.nb(f))-S
class Bub:
    def __init__(s,W,x,eps):
        s.W=W; s.x=x; Fn,Fc,Fw=CL.build_F(eps); s.Fn,s.Fc=Fn,Fc; s.w=np.array([1.0,x,x*x])
        s.A={}
        for nm,up in (('c',Fc),('n',Fn)):
            for nm2,dn in (('c',Fc),('n',Fn)):
                s.A[nm+nm2]=np.einsum('l,r,blr,trm->btlm',s.w,s.w,up,dn)*s.w[None,:,None,None]
        s.lam=1.0
        V=s.allR(); V2=s.apply(V,['cc']*W); s.lam=V2.reshape(-1)[-1]/V.reshape(-1)[-1]
    def allR(s):
        V=np.zeros((3,)*s.W); V[(2,)*s.W]=1.0; return V
    def apply(s,V,kinds):
        W=s.W; out=np.zeros((3,)*W)
        for l0 in range(3):
            X=V[None,...].copy()*0; X=np.zeros((3,)+V.shape); X[l0]=V    # X[l, t_0..t_{i-1}, b_i..b_{W-1}]
            for i in range(W):
                A=s.A[kinds[i]]                                         # [b,t,l,m]
                # move axis: X has l at 0, then i t-axes, then b_i at position 1+i
                X=np.moveaxis(X,1+i,1)                                   # [l, b_i, t_0..t_{i-1}, b_{i+1}..]
                X=np.tensordot(A,X,axes=([0,2],[1,0]))                   # [t_i, m, t_0..t_{i-1}, b_{i+1}..]
                X=np.moveaxis(X,1,0)                                     # [m, t_i, t_0.., b_{i+1}..]
                X=np.moveaxis(X,1,1+i)                                   # [m, t_0..t_i, b_{i+1}..]
            out+=X[l0]
        return out/s.lam
    def dG(s,core):
        W=s.W; reg=set(core)|wallset(core)
        mi=min(i for i,j,t in reg); reg=[(i-mi,j,t) for i,j,t in reg]
        if max(i for i,j,t in reg)>W-2: return None
        rowsd={}
        for i,j,t in reg: rowsd.setdefault(j,{})[(i,t)]=1
        js=sorted(rowsd); V=s.allR()
        for j in range(js[0]-1,js[-1]+2):
            k=[]
            for i in range(W):
                u='n' if (i,0) in rowsd.get(j,{}) else 'c'; d='n' if (i,1) in rowsd.get(j,{}) else 'c'
                k.append(u+d)
            V=s.apply(V,k)
        val=V[(2,)*W]
        return -np.log(val) if val>0 else None
if __name__=='__main__':
    W=int(sys.argv[1]); D=float(sys.argv[2]); eps=float(sys.argv[3]); nmax=int(sys.argv[4])
    B=Bub(W,D/3,eps); t0=time.time(); S=C2.minshapes(nmax); out=[]
    for n in range(1,nmax+1):
        for sh in sorted(S[n],key=lambda q:(walls(q),C2.perim(q)))[:3]:
            g=B.dG(sh)
            if g is None: continue
            out.append((n,walls(sh),g))
        r=[o for o in out if o[0]==n]
        if r: print(n,min(r,key=lambda o:o[2])[1],round(min(o[2] for o in r),3),f'{time.time()-t0:.0f}s',flush=True)
    pickle.dump(out,open(f'mps_W{W}_D{D}_e{eps}.pkl','wb'))
