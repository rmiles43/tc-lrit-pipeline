import numpy as np, itertools
import area as A0
eps=16.69
def analyse_branch(D,W,open_only):
    lam=D/3; A,ph=A0.row_tensor(lam,eps)
    if open_only: A[:, :, 2, :]=0; A[:, 2, :, :]=0; A[2,:,:,:]=0; A[:,:,:,2]=0
    # reuse column_matrix logic with this A
    n=3**W; M=np.zeros((n,n))
    for si in range(n):
        sl=np.unravel_index(si,[3]*W); vec={}
        for h0 in range(3):
            cur={((),h0):1.0}
            for r in range(W):
                nxt={}
                for (pref,h),w in cur.items():
                    for sr in range(3):
                        for ht in range(3):
                            a=A[h,sl[r],sr,ht]
                            if a==0: continue
                            k=(pref+(sr,),ht); nxt[k]=nxt.get(k,0)+w*a
                cur=nxt
            for (pref,h),w in cur.items():
                if h==h0: vec[pref]=vec.get(pref,0)+w
        for pref,w in vec.items(): M[si,np.ravel_multi_index(pref,[3]*W)]+=w
    ev,R=np.linalg.eig(M); j=np.argmax(ev.real); r=np.abs(R[:,j].real)
    evl,L=np.linalg.eig(M.T); l=np.abs(L[:,np.argmax(evl.real)].real)
    p=l*r; p/=p.sum(); st=np.array(list(itertools.product(range(3),repeat=W)))
    flone=(p*(st==1).sum(1)).sum()/W; frec=(p*(st==2).sum(1)).sum()/W
    return flone,frec,np.log(ev[j].real)/W
Z=lambda D:1+D+D**6/729
print("   D   | single-triangle Q  deficit D/Z | lattice equilibrium: f_lone f_rec Q_lat deficit | lattice open branch: Q_open deficit_open | ln-lambda open-closed")
for D in [0.5,1,1.5,2,2.29,2.6,3.0,3.46,4.0,5.0,6.0,8.0]:
    W=5
    fl,fr,fe=analyse_branch(D,W,False); fo,_,fopen=analyse_branch(D,W,True)
    Qeq=min(1,3*fl+fr) if fr<0.5 else 1-3*0*0  # closed phase: all faces k=6
    Qeq=3*fl if fr<0.5 else 1.0
    Qo=3*fo
    print(" %5.2f |    %.3f          %.3f      |   %.3f  %.3f  %.3f  %.3f        |   %.3f   %.3f    | %+.3f"%(D,1-1/Z(D),D/Z(D),fl,fr,Qeq,D*(1-Qeq),Qo,D*(1-Qo),fe-fopen))
