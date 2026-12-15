"""TC-LRIT II, Section 10 and Appendix C: halo model with log-normal scatter sigma* (dex) in M* at fixed M_peak.
Median relation M* = A (M_peak/1e10)^alpha. For an observed M*, log M_peak given M* is Gaussian about
m0 = 10 + log(M*/A)/alpha with width sigma*/alpha, shifted by the subhalo mass function dN/dlnM ~ M^-0.9 by
-0.9 ln10 (sigma*/alpha)^2. Each galaxy's likelihood is marginalized over log M_peak (Gauss-Hermite, NODES nodes);
statistic -2 sum ln <exp(-pull^2/2)> (equals chi2 at sigma* = 0). Satellites with survivors, field dwarfs
Jacobi-bounded. Usage: python3 smhm_scatter.py ALPHA [NODES]"""
import os, sys, numpy as np
R='/home/claude/work/pipeline'; W=R+'/.work'; os.chdir(W+'/emerge')
ALPHA=float(sys.argv[1]); NODES=int(sys.argv[2]) if len(sys.argv)>2 else 7
src=open(W+'/rev6/sat_surv.py').read().split('print("N =",len(rows))')[0].replace('Mp=1e10*(Mst/A)**(1/1.8); c=cDM(Mp)','Mp=A; c=cDM(Mp)')
exec(src)                                  # predict(n,h,d,L,Re,Mp,mode): A slot now carries M_peak
B=open(R+'/paper4/satellites/bounding.py').read(); exec(B[B.index('Lv=lambda'):B.index('A=min(')])
SAT=[(n,h,d,L,Re,s,em,ep) for n,h,d,L,Re,s,em,ep in rows]
FLD=[(n,h,d,L,Re,s,em,ep) for n,L,Re,s,em,ep,h,d in FIELD]
xh,wh=np.polynomial.hermite_e.hermegauss(NODES); wh=wh/wh.sum()
def stat(A,sig,gal):
    tot=0.0; med=[]
    for n,h,d,L,Re,s,em,ep in gal:
        m0=10+np.log10(2*L/A)/ALPHA; sm=sig/ALPHA; mu=m0-0.9*np.log(10)*sm**2
        ms=mu+sm*xh if sig>0 else np.array([m0]); ww=wh if sig>0 else np.array([1.0])
        pr=np.array([predict(n,h,d,L,Re,10**m,'surv') for m in ms])
        like=np.sum(ww*np.exp(-0.5*np.array([J.pull(p,s,em,ep) for p in pr])**2))
        tot+=-2*np.log(max(like,1e-300)); med.append(np.sum(ww*pr)/s)
    return tot,np.array(med)
Lf=np.array([x[3] for x in FLD]); faint=Lf<1e6; Ls=np.array([x[3] for x in SAT]); uf=Ls<1e5
print(f"alpha = {ALPHA}, {NODES} nodes")
print(f"{'sigma*':>6s} {'A':>8s} {'sat':>6s} {'field':>6s} {'faint':>6s} {'total':>6s} | {'sat med':>7s} {'UF med':>6s} {'faint med':>9s}")
Agrid={1.8:np.logspace(7.0,8.0,5),2.1:np.logspace(8.0,9.0,5),2.4:np.logspace(7.5,8.5,5),2.7:np.logspace(7.75,8.75,5)}[ALPHA]
for sig in (0.0,0.3,0.6,1.0):
    best=None
    for A in Agrid:
        ss,ms=stat(A,sig,SAT); sf,mf=stat(A,sig,FLD); t=ss+sf
        if best is None or t<best[0]: best=(t,A,ss,sf,mf,ms)
    t,A,ss,sf,mf,ms=best; _,_=0,0
    sfa=stat(A,sig,[g for g,f in zip(FLD,faint) if f])[0]
    print(f"{sig:6.1f} {A:8.1e} {ss:6.0f} {sf:6.1f} {sfa:6.1f} {t:6.0f} | {np.median(ms):7.2f} {np.median(ms[uf]):6.2f} {np.median(mf[faint]):9.2f}",flush=True)
