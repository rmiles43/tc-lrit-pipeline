"""TC-LRIT II, Section 10 and Appendix C: halo adjustment. The closed-phase halo of a dwarf is an NFW halo of peak mass
M_peak = 1e10 Msun (M*/A)^(1/alpha), M* = 2 L_V (abundance matching), concentration c(M) of Dutton & Maccio (2014),
non-baryonic share 0.843, truncated at the Jacobi radius about the host. TC-LRIT IV fits A with alpha = 1.8.
Here alpha is freed and fitted jointly: 72 satellites (survivors) + 12 field dwarfs, the field dwarfs either
(i) unbounded (TC alone) or (ii) Jacobi-bounded about the nearest giant. Check: survivors of the field dwarfs
recomputed independently (bounding.py method B) at the best joint fit."""
import os, numpy as np
R='/home/claude/work/pipeline'; W=R+'/.work'; os.chdir(W+'/emerge')
src=open(W+'/rev6/sat_surv.py').read().split('print("N =",len(rows))')[0].replace('(Mst/A)**(1/1.8)','(Mst/A)**(1/ALPHA)')
ALPHA=1.8; exec(src)
B=open(R+'/paper4/satellites/bounding.py').read()
exec(B[B.index('Lv=lambda'):B.index('A=min(')])          # FIELD table
Lf=np.array([x[1] for x in FIELD]); faint=Lf<1e6
def field(A,mode):
    z=[];r=[]
    for n,L,Re,s,em,ep,h,d in FIELD:
        p=predict(n,h,d,L,Re,A,mode); z.append(J.pull(p,s,em,ep)); r.append(p/s)
    return np.array(z),np.array(r)
print(f"{'alpha':>5s} {'A':>8s} {'chi2 sat':>8s} {'sat med':>7s} {'UF med':>6s} | {'field bounded chi2':>18s} {'faint med':>9s} {'bright med':>10s} | {'total':>6s} | unbounded: chi2 {'faint med':>9s}")
best={}
for ALPHA in (1.8,2.1,2.4,2.7,3.0):
    exec(src.split('def stats')[0].split('def predict')[1].join(['def predict',''])) if False else None
    for A in np.logspace(6.0,9.5,15):
        chi,med,rat=stats(A,'surv'); Ls=np.array([x[3] for x in rows]); uf=Ls<1e5
        zb,rb=field(A,'surv'); zt,rt_=field(A,'TC'); tot=chi+np.sum(zb**2)
        if ALPHA not in best or tot<best[ALPHA][0]: best[ALPHA]=(tot,A,chi,np.sum(zb**2),np.median(rb[faint]),np.median(rb[~faint]),med,np.median(rat[uf]),np.sum(zt**2),np.median(rt_[faint]))
    t,A,chi,cb,fm,bm,med,ufm,ct,ftm=best[ALPHA]
    print(f"{ALPHA:5.1f} {A:8.1e} {chi:8.0f} {med:7.2f} {ufm:6.2f} | {cb:18.1f} {fm:9.2f} {bm:10.2f} | {t:6.0f} | {ct:16.1f} {ftm:9.2f}")
ALPHA=min(best,key=lambda k: best[k][0]); A=best[ALPHA][1]
print(f"best joint: alpha = {ALPHA}, A = {A:.1e}")
exec(B[B.index('def halo'):B.index('print(f"\\n{')].replace('Mp=1e10*(Mst/A)**(1/1.8)','Mp=1e10*(Mst/A)**(1/ALPHA)'))
print("check (independent survivor calculation, method B) at the best joint fit:")
for n,L,Re,s,em,ep,h,d in FIELD:
    Mst,Mp,c,r200=halo(L); rt=rjac(Mp,c,d,h); f,sB,rfill=methodB(L,Re,rt,Mp,c)
    print(f"   {n:12s} M_peak {Mp:.1e} r_fill {rfill:5.0f} r_J {rt:5.0f} f_surv {f:.2f}  pred/obs A {predict(n,h,d,L,Re,A,'surv')/s:.2f}  B {sB/s:.2f}")
