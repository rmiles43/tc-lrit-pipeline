import numpy as np, warnings, sys; warnings.filterwarnings('ignore')
import marg as M
a0=M.a0; Z=lambda D:1+D+D**6/729
Dst,s1=(729/5)**(1/6),0.65665; Dg=np.logspace(-9,6,80001)
o=np.load('marg.npy',allow_pickle=True); names=list(o[:,0]); c_tc=o[:,1].astype(float).sum()
for s2 in [0.85,1.0,1.14,1.33]:
    Dend=Dst+(s2-s1)/0.9    # rise with slope 0.9 (as lattice) then flat
    def s_(D): s=D/Z(D); return np.where(D>Dst,np.minimum(s1+0.9*(D-Dst),s2),s)
    Xg=Dg-s_(Dg)
    M.g_pl=lambda gb,Xg=Xg: a0*np.exp(np.interp(np.log(np.maximum(gb,1e-30)/a0),np.log(Xg),np.log(Dg)))
    tot=0; tf=0
    for n in names:
        (c,_),_=M.fit(n,'PL'); tot+=c
        (cf,_),_=M.fit(n,'PL',floor=5.0); tf+=cf
    print("level %.2f a_D (%.2e m/s2): chi2=%.0f (TC %.0f, diff %+.0f) | with 5 km/s floor chi2=%.0f"%(s2,s2*0.9e-10,tot,c_tc,tot-c_tc,tf),flush=True)
