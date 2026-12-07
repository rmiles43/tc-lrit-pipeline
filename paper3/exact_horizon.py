import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, sys
sys.path.insert(0,WORK+'/a0')
import cluster2 as C2
from scipy.optimize import brentq
def walls(sh): S=set(sh); return len(set(g for f in sh for g in C2.nb(f))-S)
def wmin_list(N,keep=80):
    cur={C2.canon([(0,0,0)])}; out=[3]
    for k in range(2,N+1):
        nxt=set()
        for cl in cur:
            S=set(cl)
            for f in cl:
                for g in C2.nb(f):
                    if g not in S: nxt.add(C2.canon(list(S|{g})))
        wm=min(walls(x) for x in nxt); cur=set([x for x in nxt if walls(x)==wm][:keep]); out.append(wm)
    return np.array(out)
Wm=wmin_list(160); nn=np.arange(1,len(Wm)+1)
lnR=np.log(1.658e26/1.682e-15)
res={}
for eps in (16.31,17.69):
    d=np.load(f'clwpe_W7_{eps}.npy')
    best={}
    for n,P,Wl,g in d:
        if n not in best or g<best[n][1]: best[n]=(Wl,g)
    n=np.array(sorted(best)); Wl=np.array([best[k][0] for k in n]); G=np.array([best[k][1] for k in n])
    A=np.vstack([Wl,-n,np.ones_like(n)]).T; (a,b,c),*_=np.linalg.lstsq(A,G,rcond=None)
    r=abs(G-A@[a,b,c]).max()
    g=a*Wm-b*nn+c; k=np.argmax(g); B=g[k]
    att=np.maximum(Wm,1.0); J=1/np.sum(np.exp(g[:k+80]-B)/att[:k+80])   # prefactor (J e^{B}) per attempt
    lnpre=np.log(J)
    res[eps]=(a,b,c,B,nn[k],lnpre)
    print(f"eps={eps}: fit dG = {a:.3f}*walls - {b:.3f}*n + {c:.3f} (max|res| {r:.2f}); per-wall cost a = eps - {eps-a:.2f}")
    print(f"   exact barrier B = {B:.1f} nats at n* = {nn[k]} faces ({Wm[k]} wall faces);  ln prefactor (Becker-Doring) = {lnpre:+.2f}")
    print(f"   horizon balance needs B - ln pref = ln(R/d_p) = {lnR:.1f}; here B - ln pref = {B-lnpre:.1f}")
# interpolate: assume per-wall coefficient a = eps - delta (delta from fits), b,c ~ averaged
d1,d2=16.31-res[16.31][0],17.69-res[17.69][0]; delta=0.5*(d1+d2); b=0.5*(res[16.31][1]+res[17.69][1]); c=0.5*(res[16.31][2]+res[17.69][2])
def bal(eps):
    g=(eps-delta)*Wm-b*nn+c; k=np.argmax(g); B=g[k]; J=1/np.sum(np.exp(g[:k+80]-B)/np.maximum(Wm[:k+80],1)); return B-np.log(J)-lnR
e_req=brentq(bal,12,22)
print(f"\nexact-lattice horizon rule: eps1 required = {e_req:.2f} nats (delta={delta:.2f}, b={b:.3f})")
for dl in (-1,1):   # +-1 e-fold in the rate condition
    print(f"  rate condition x e^{dl:+d}: eps1 = {brentq(lambda e: bal(e)-dl,12,22):.3f}")
# shape entropy: free energy of size-n clusters = -ln sum_shapes e^{-G_shape}; with G_shape = a*W - b n + c, use shape counts by W (exact to n=34)
import pickle
sc=pickle.load(open(WORK+'/a0/shapecount_34_1.pkl','rb'))
def bal_S(eps):
    a=eps-delta; g=a*Wm-b*nn+c
    for n_ in range(1,35):
        Z=sum(cnt*np.exp(-(a*w)) for w,cnt in sc[n_].items())
        g[n_-1]=-np.log(Z)-b*n_+c
    # beyond 34: add the entropy per face from the last points (linear in n)
    Sl=np.array([np.log(sum(cnt*np.exp(-a*(w-min(sc[m])) ) for w,cnt in sc[m].items())) for m in range(20,35)])
    p=np.polyfit(np.arange(20,35),Sl,1)
    g[34:]-=np.polyval(p,nn[34:])
    k=np.argmax(g); B=g[k]; J=1/np.sum(np.exp(g[:k+80]-B)/np.maximum(Wm[:k+80],1)); return B-np.log(J)-lnR, B, nn[k]
e_S=brentq(lambda e: bal_S(e)[0],12,22)
print(f"with shape entropy (exact counts to n=34): eps1 required = {e_S:.2f};  barrier at 16.31: {bal_S(16.31)[1]:.1f} at n*={bal_S(16.31)[2]}")
print("fit residual 2.4 nats in G at the barrier ->", round(2.4*0.082/1.0,2), "nat-equivalent if read as e-folds")
print()
for e in (16.31,17.61,17.69,18.00):
    d0=bal(e); dS=bal_S(e)[0]
    print(f"eps1={e}: ln R offset (compact) {d0:+.1f}, (with shape entropy) {dS:+.1f} -> Lambda_pred/Lambda_obs = 10^{-2*dS/np.log(10):+.1f}")
