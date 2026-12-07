# Exact lattice free energy of closed clusters of n faces in the open plate (transfer matrix, GD lattice model).
import numpy as np, sys
from scipy.linalg import eig
import tm
Fn,Fc,Fw=tm.F_noclosed,tm.F_closed,tm.F_open_wall
def build_F(eps):
    Ep=np.exp(-eps)
    def face(a,b,c):
        s=[a,b,c]; nL=s.count(1); nR=s.count(2)
        if (nL==0 and nR==0) or (nL==1 and nR==0) or nR==3: return 1.0
        return Ep
    F=np.array([[[face(a,b,c) for c in range(3)] for b in range(3)] for a in range(3)])
    Fn=F.copy(); Fn[2,2,2]=0; Fc=np.zeros_like(F); Fc[2,2,2]=1
    return Fn,Fc,Fn.copy()
def rowg(W,x,up,dn):
    w=np.array([1.0,x/2,x*x]); G=None
    for i in range(W):
        A=np.einsum('l,r,blr,trm->btlm',w,w,up[i],dn[i])*w[None,:,None,None]
        G=A if G is None else np.einsum('BTam,btmn->BbTtan',G,A).reshape(G.shape[0]*3,G.shape[1]*3,3,3)
    return np.einsum('btaa->bt',G)
def nbrs(f,W):
    k,i,s=f
    if s=='u': return [(k,i,'d'),(k,(i-1)%W,'d'),(k-1,i,'d')]
    return [(k,i,'u'),(k,(i+1)%W,'u'),(k+1,i,'u')]
def dG(cluster,W,x,F3):
    Fn,Fc,Fw=F3
    T=rowg(W,x,[Fn]*W,[Fn]*W)
    ev,vl,vr=eig(T,left=True); j=np.argmax(ev.real); lam=ev[j].real
    u=np.abs(vl[:,j].real); v=np.abs(vr[:,j].real)
    C=set(cluster); N=set(g for f in C for g in nbrs(f,W))-C
    rows=sorted(set(f[0] for f in C|N)); M=np.eye(len(u))
    for k in range(rows[0],rows[-1]+1):
        up=[Fn]*W; dn=[Fn]*W
        for (kk,i,s) in C|N:
            if kk!=k: continue
            tab=Fc if (kk,i,s) in C else Fw
            if s=='u': up=up[:]; up[i]=tab
            else: dn=dn[:]; dn[i]=tab
        M=M@rowg(W,x,up,dn)
    K=rows[-1]-rows[0]+1
    return -np.log((u@M@v)/(lam**K*(u@v)))
def grow(nmax,W):
    # greedy compact growth: add the face with most closed neighbours (ties: nearest centre)
    C=[(0,2,'u')]
    seq=[list(C)]
    while len(C)<nmax:
        cand=set(g for f in C for g in nbrs(f,W))-set(C)
        def score(g): return (sum(1 for h in nbrs(g,W) if h in C), -abs(g[0]-0.3)-0.3*abs(g[1]-2.5))
        C.append(max(cand,key=score)); seq.append(list(C))
    return seq
if __name__=="__main__":
    W=int(sys.argv[1]); D=float(sys.argv[2]); eps=float(sys.argv[3]); nmax=int(sys.argv[4])
    F3=build_F(eps); x=D/3
    for C in grow(nmax,W):
        print(len(C), round(dG(C,W,x,F3),2), flush=True)
