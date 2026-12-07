import numpy as np, tm
from scipy.optimize import brentq
from scipy.linalg import eig
F,Fn,Fc,Fw=tm.F,tm.F_noclosed,tm.F_closed,tm.F_open_wall
def rowg(W,x,up,dn,fb={},ft={}):
    w=np.array([1.0,x/2,x*x])        # lone relation: factor 1/2 (reproduces GD D_m = 3.46)
    G=None
    for i in range(W):
        A=np.einsum('l,r,blr,trm->btlm',w,w,up[i],dn[i])
        if i in fb: m=np.zeros(3); m[fb[i]]=1; A=A*m[:,None,None,None]
        if i in ft: m=np.zeros(3); m[ft[i]]=1; A=A*m[None,:,None,None]
        A=A*w[None,:,None,None]
        G=A if G is None else np.einsum('BTam,btmn->BbTtan',G,A).reshape(G.shape[0]*3,G.shape[1]*3,3,3)
    return np.einsum('btaa->bt',G)
def fopen(W,x):
    T=rowg(W,x,[Fn]*W,[Fn]*W); return np.log(np.max(np.linalg.eigvals(T).real))/(2*W)
def Dm(W): return brentq(lambda D: fopen(W,D/3)-3*np.log(D/3),2,6)
def dF(W,x):
    T=rowg(W,x,[Fn]*W,[Fn]*W)
    ev,vl,vr=eig(T,left=True); k=np.argmax(ev.real); lam=ev[k].real
    u=np.abs(vl[:,k].real); v=np.abs(vr[:,k].real)
    dn_m1=[Fn]*W; dn_m1[0]=Fw
    Tm1=rowg(W,x,[Fn]*W,dn_m1,ft={0:2})
    up0=[Fn]*W; up0[0]=Fc; dn0=[Fn]*W; dn0[0]=Fw; dn0[W-1]=Fw
    T0=rowg(W,x,up0,dn0,fb={0:2})
    r=(u@Tm1@T0@v)/(lam**2*(u@v))
    return -np.log(r)
eps_p=3*5.8710
for W in (4,5,6,7):
    D=Dm(W); x=D/3
    dg=2*(3*np.log(x/1)-fopen(W,2.05/3)) if False else 2*(3*np.log(2.05/3)-fopen(W,2.05/3))
    print(f"W={W}: D_m={D:.4f}  dg(2.05)/vertex={dg:.3f}  dF(one closed face, at D_m)={dF(W,x):.3f} nats", flush=True)
