# Exact transfer matrix for the plate lattice model of GD Section 4.5:
# fugacity x=D/3 per directed relation; edge states 0 (empty, w=1), L (lone, w=x: two orientations x 1/2),
# R (reciprocated, w=x^2). Face weight: vacuum, one lone edge, or closed (all R) -> 1; anything else (partial) -> e^{-eps_p}.
# Cylinder of width W; rows of W up + W down faces; state = horizontal edges between rows.
import numpy as np, sys
from scipy.optimize import brentq
eps_p=3*5.8710; Ep=np.exp(-eps_p)
def face(a,b,c):
    s=[a,b,c]; nL=s.count(1); nR=s.count(2)
    if nL==0 and nR==0: return 1.0
    if nL==1 and nR==0: return 1.0
    if nR==3: return 1.0
    return Ep
F=np.array([[[face(a,b,c) for c in range(3)] for b in range(3)] for a in range(3)])
F_noclosed=F.copy(); F_noclosed[2,2,2]=0.0
F_closed=np.zeros_like(F); F_closed[2,2,2]=1.0
F_open_wall=F.copy(); F_open_wall[2,2,2]=0.0   # face forced NOT closed
def row(W,x,up=None,dn=None,force_b=None,force_t=None,force_d=None):
    """T[b,t] for one row. up[i],dn[i]: face tables; force_*: dict site->state."""
    w=np.array([1.0,x,x*x])
    up=up or [F]*W; dn=dn or [F]*W
    # site tensor A_i[b_i,t_i,l_i,l_{i+1}] = sum_r w(l_i) w(r) up(b,l,r) dn(t,r,l')
    G=None
    for i in range(W):
        wl=w.copy(); wr=w.copy()
        if force_d and ('l',i) in force_d: m=np.zeros(3); m[force_d[('l',i)]]=1; wl=wl*m
        if force_d and ('r',i) in force_d: m=np.zeros(3); m[force_d[('r',i)]]=1; wr=wr*m
        A=np.einsum('l,r,blr,trm->btlm',wl,wr,up[i],dn[i])
        if force_b and i in force_b: m=np.zeros(3); m[force_b[i]]=1; A=A*m[:,None,None,None]
        if force_t and i in force_t: m=np.zeros(3); m[force_t[i]]=1; A=A*m[None,:,None,None]
        A=A*w[None,:,None,None]          # weight of top horizontal edge counted here
        if G is None: G=A.reshape(3,3,3,3)    # (b,t,l0,l1)
        else:
            G=np.einsum('BTam,btmn->BbTtan',G,A).reshape(G.shape[0]*3,G.shape[1]*3,3,3)
    T=np.einsum('btaa->bt',G)
    return T
def lam(T):
    ev=np.linalg.eigvals(T); return np.max(ev.real)
def f_open(W,x):
    T=row(W,x,up=[F_noclosed]*W,dn=[F_noclosed]*W); return np.log(lam(T))/(2*W)
def Dm(W):
    g=lambda D: f_open(W,D/3)-3*np.log(D/3)
    return brentq(g,2.0,6.0)
if __name__=="__main__":
    for W in range(3,int(sys.argv[1]) if len(sys.argv)>1 else 7):
        print(W, "D_m =", round(Dm(W),4), flush=True)
