import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
# Step 1: entropy across a cut of length W in the plate lattice (GD conventions, tm.py), closed faces allowed.
# Quantum part: each reciprocated link crossing the cut is a maximally entangled qubit pair, ln 2 each.
# Classical part: mutual information between the two sides, I(X_-1; X_0) of the column Markov chain.
import numpy as np, itertools, sys
sys.path.insert(0,WORK+'/sent')
mult=np.array([1.,2.,1.])
def row_tensor(lam,eps):
    ph=np.full(7,np.exp(-eps)); ph[0]=1; ph[1]=0.5; ph[6]=1.0
    f=mult*lam**np.arange(3); A=np.zeros((3,3,3,3))
    for h,sl,sr,ht,m in itertools.product(range(3),repeat=5):
        A[h,sl,sr,ht]+=f[m]*ph[sl+m+h]*ph[m+sr+ht]*f[sr]*f[ht]
    return A,ph
def column_matrix(D,eps,W):
    lam=D/3; A,ph=row_tensor(lam,eps)
    # periodic in the vertical direction: horizontal edge wraps (torus strip)
    G=None
    for r in range(W):
        G=A if G is None else np.einsum('BTam,mtbn->BTabn',G.reshape(3,3,-1,3) if False else G,A) if False else G
    # build with explicit loop over states
    n=3**W; M=np.zeros((n,n))
    for si in range(n):
        sl=np.unravel_index(si,[3]*W)
        # contract rows with periodic h: sum over h0
        vec={}
        for h0 in range(3):
            # state: dict over (sr tuple prefix, h) -> weight
            cur={((),h0):1.0}
            for r in range(W):
                nxt={}
                for (pref,h),w in cur.items():
                    for sr in range(3):
                        for ht in range(3):
                            a=A[h,sl[r],sr,ht]
                            if a==0: continue
                            key=(pref+(sr,),ht); nxt[key]=nxt.get(key,0)+w*a
                cur=nxt
            for (pref,h),w in cur.items():
                if h==h0: vec[pref]=vec.get(pref,0)+w
        for pref,w in vec.items(): M[si,np.ravel_multi_index(pref,[3]*W)]+=w
    return M
def analyse(D,eps,W):
    M=column_matrix(D,eps,W)
    ev,R=np.linalg.eig(M); j=np.argmax(ev.real); r=np.abs(R[:,j].real); lam=ev[j].real
    evl,L=np.linalg.eig(M.T); l=np.abs(L[:,np.argmax(evl.real)].real)
    p=l*r; p/=p.sum()
    states=np.array(list(itertools.product(range(3),repeat=W)))
    nrec=(states==2).sum(1); nlone=(states==1).sum(1)
    rfrac=(p*nrec).sum()/W
    P2=(l[:,None]*M*r[None,:])/(lam*(l@r))
    with np.errstate(divide='ignore',invalid='ignore'):
        I=np.nansum(P2*np.log(P2/(p[:,None]*p[None,:])))
    return rfrac,I,(p*nlone).sum()/W
if __name__=='__main__':
    eps=16.69
    for D in (0.5,1.0,2.0,3.0,3.4614,4.0,6.0,7.9475,16.21):
        Z=1+D+D**6/729; Q=1-1/Z; Pc=(D**6/729)/Z
        rows=[analyse(D,eps,W) for W in (2,3,4,5,6)]
        print(f'D={D:7.4f} single-triangle Q={Q:.4f} closed-prob={Pc:.4f} | lattice recip. fraction r(W=2..6)='+' '.join(f'{a:.4f}' for a,_,_ in rows)+
              ' | quantum S/W=ln2*r='+f'{np.log(2)*rows[-1][0]:.4f}'+' | classical I(W)='+' '.join(f'{b:.3f}' for _,b,_ in rows),flush=True)
