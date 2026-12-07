import numpy as np, defect, tm
from scipy.optimize import brentq
src=open('defect.py').read().split('def fopen')[0]
def rowg2(W,x,up,dn,lone):
    w=np.array([1.0,lone*x,x*x]); G=None
    for i in range(W):
        A=np.einsum('l,r,blr,trm->btlm',w,w,up[i],dn[i]); A=A*w[None,:,None,None]
        G=A if G is None else np.einsum('BTam,btmn->BbTtan',G,A).reshape(G.shape[0]*3,G.shape[1]*3,3,3)
    return np.einsum('btaa->bt',G)
def fo(W,x,lone): T=rowg2(W,x,[defect.Fn]*W,[defect.Fn]*W,lone); return np.log(np.max(np.linalg.eigvals(T).real))/(2*W)
for W in (5,6):
    for D in (16.2107,6*np.e):
        a=fo(W,D/3,0.5); b=fo(W,D/3,1.0)
        print(f"W={W} D={D:.3f}: dg paper={2*(3*np.log(D/3)-a):.4f}  dg per-edge={2*(3*np.log(D/3)-b):.4f}",flush=True)
    Dm=brentq(lambda D: fo(W,D/3,1.0)-3*np.log(D/3),2,8); print(f"  per-edge coexistence D_m={Dm:.4f}",flush=True)
