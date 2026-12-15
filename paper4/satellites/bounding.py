"""TC-LRIT II, Section 10 and Appendix C: candidate boundaries that would bound the open domain of every dwarf, satellite or field.
A domain keeps survivors only if its boundary r_bound lies inside r_fill, the radius within which the TC capacity
can hold the whole closed-phase halo (beyond r_fill there is always room, Proposition 2).
Candidates:
  (1) turnaround radius against the Hubble flow, r_ta = (8 G M t^2 / pi^2)^(1/3), M = the dwarf's total mass;
  (2) a hot boundary (P7): requires f_hot >= 1/2; isolated dwarfs hold no hot gas, so it is absent;
  (3) the Jacobi radius about the dominant giant neighbour (MW or M31 at the present distance), the satellites'
      own kink (TC-LRIT IV, Section 6), applied to every dwarf.
Survivors under (3): method A, the satellites' code (predict(..., 'surv')); method B, an independent calculation of
f_surv = 1 - M_cap(<r_t)/M_d(<r_t) and a Wolf-estimator dispersion from g(r_1/2) with the survivors added.
Halo masses from the satellites' abundance matching (A fitted to the 72 satellites)."""
import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')
import numpy as np
cwd=_os.getcwd(); _os.chdir(WORK+'/emerge')
src=open(WORK+'/rev6/sat_surv.py').read().split('print("N =",len(rows))')[0]; exec(src)
_os.chdir(cwd)
Gk=4.30091e-6; GGyr=4.498e-6
# name, L_V, R_e circularized or as published (kpc), sigma, -err, +err, nearest host, distance to it (kpc)
# Bright: Kirby et al. 2014 (R_e as published); nearest-host distances from Higgs et al. 2021 (Solo IV) D_min.
# Faint: Solo IV, Taibi et al. 2020 (Tucana sigma), Li et al. 2017 / Crnojevic et al. 2016 (Eridanus II); R_e = a sqrt(1-e).
Lv=lambda MV: 10**(-0.4*(MV-4.83))
FIELD=(('NGC 6822',98e6,0.478,23.2,1.2,1.2,'MW',563),('IC 1613',100e6,1.040,10.8,0.9,1.0,'M31',503),
       ('VV 124',9.0e6,0.272,9.6,1.2,1.3,'M31',1219),('Pegasus dIrr',6.6e6,0.695,12.3,1.1,1.2,'M31',463),
       ('Leo A',6.0e6,0.354,6.7,1.2,1.4,'MW',722),('Cetus',3.0e6,0.612,8.3,1.0,1.0,'M31',679),
       ('Aquarius',1.2e6,0.342,7.9,1.6,1.9,'MW',981),
       ('Phoenix',Lv(-9.89),0.274*np.sqrt(0.70),9.3,0.7,0.7,'MW',409),('Leo T',Lv(-8.3),0.167*np.sqrt(0.88),7.5,1.6,1.6,'MW',418),
       ('Tucana',Lv(-9.54),0.284*np.sqrt(0.52),6.2,1.3,1.6,'MW',883),('Eridanus II',Lv(-7.1),0.280*np.sqrt(0.52),6.9,0.9,1.2,'MW',366),
       ('And XXVIII',Lv(-9.1),0.316*np.sqrt(0.58),6.6,2.1,2.9,'M31',374))
A=min(((stats(Aa,"surv")[0],Aa) for Aa in np.logspace(4.5,10,23)))[1]   # grid of sat_local.py (TC-LRIT IV satellite fit)
print(f"Satellite fit (survivors): A = {A:.1e}; satellites median pred/obs {stats(A,'surv')[1]:.2f}, TC alone {stats(1e6,'TC')[1]:.2f}")
def halo(L):
    Mst=2*L; Mp=1e10*(Mst/A)**(1/1.8); c=cDM(Mp); r200=(3*Mp/(4*np.pi*200*rho_c))**(1/3); return Mst,Mp,c,r200
def rjac(Mp,c,d,h):
    rt=10.0
    for _ in range(40): rt=d*(nfw_M(rt,Mp,c)/(3*host_M(d,h)))**(1/3)
    return rt
def methodB(L,Re,rt,Mp,c):
    Mst=2*L; r=np.logspace(-3,3.5,20000); Mr=Mst*(r/Re)**3/(1+(r/Re)**2)**1.5; gN=G*Mr*Ms/(r*kpc)**2
    gT=J.g_own(gN); Mcap=(gT-gN)*(r*kpc)**2/(G*Ms); Md=nfw_M(np.minimum(r,rt),Mp,c)
    f=max(0.0,1-np.interp(rt,r,Mcap)/nfw_M(rt,Mp,c)); r12=4/3*Re
    g12=np.interp(r12,r,gT)+G*f*np.interp(r12,r,Md)*Ms/(r12*kpc)**2
    rfill=np.interp(nfw_M(1e3,Mp,c),Mcap,r)
    return f,np.sqrt(g12*r12*kpc/3)/1e3,rfill
print(f"\n{'Galaxy':12s} {'L_V':>8s} {'r_fill':>7s} {'r_ta':>6s} {'r_J':>6s} {'f_surv':>7s}  {'TC alone':>8s} {'bounded A':>9s} {'bounded B':>9s}  (pred/obs)")
res={'TC':[],'A':[],'B':[]}; zz={'TC':[],'A':[]}; Lall=[]
for n,L,Re,s,em,ep,h,d in FIELD:
    Mst,Mp,c,r200=halo(L); rt=rjac(Mp,c,d,h)
    Mtot=nfw_M(1e3,Mp,c)/0.843; rta=(8*GGyr*Mtot*13.8**2/np.pi**2)**(1/3)
    f,sB,rfill=methodB(L,Re,rt,Mp,c)
    pT=predict(n,h,d,L,Re,A,'TC'); pA=predict(n,h,d,L,Re,A,'surv')
    for k,p in (('TC',pT),('A',pA),('B',sB)): res[k].append(p/s)
    zz['TC'].append(J.pull(pT,s,em,ep)); zz['A'].append(J.pull(pA,s,em,ep)); Lall.append(L)
    print(f"{n:12s} {L:8.1e} {rfill:6.0f}k {rta:5.0f}k {rt:5.0f}k {f:7.2f}  {pT/s:8.2f} {pA/s:9.2f} {sB/s:9.2f}")
Lall=np.array(Lall)
for lab,m in (('all 12',Lall>0),('faint (L < 1e6)',Lall<1e6),('bright (L > 1e6)',Lall>=1e6)):
    print(f"   {lab:18s}: median pred/obs TC alone {np.median(np.array(res['TC'])[m]):.2f}, bounded {np.median(np.array(res['A'])[m]):.2f} (method B {np.median(np.array(res['B'])[m]):.2f}); "
          f"chi2 TC alone {np.sum(np.square(np.array(zz['TC'])[m])):.1f}, bounded {np.sum(np.square(np.array(zz['A'])[m])):.1f} for {m.sum()}")
print("\nTurnaround radius exceeds r_fill for every dwarf: it does not bound. Isolated dwarfs hold no hot gas (P7 absent).")
# Joint test: one halo normalization A for the 72 satellites (survivors) and the 12 field dwarfs (Jacobi-bounded)
print("\nJoint fit, one A for satellites (survivors) and field dwarfs (Jacobi-bounded):")
print(f"{'A':>8s} {'chi2 sat':>9s} {'chi2 field':>10s} {'chi2 faint':>10s} {'total':>7s} {'sat median':>10s} {'faint median':>12s}")
best=None
for Aa in np.logspace(6.5,9.5,13):
    cs=stats(Aa,'surv'); zf=[];rf=[];Lf=[]
    for n,L,Re,s,em,ep,h,d in FIELD:
        p=predict(n,h,d,L,Re,Aa,'surv'); zf.append(J.pull(p,s,em,ep)); rf.append(p/s); Lf.append(L)
    zf=np.array(zf); rf=np.array(rf); Lf=np.array(Lf); fa=Lf<1e6
    tot=cs[0]+np.sum(zf**2); best=min(best or (tot,Aa),(tot,Aa))
    print(f"{Aa:8.1e} {cs[0]:9.0f} {np.sum(zf**2):10.1f} {np.sum(zf[fa]**2):10.1f} {tot:7.0f} {cs[1]:10.2f} {np.median(rf[fa]):12.2f}")
print(f"   best joint A = {best[1]:.1e} (total chi2 {best[0]:.0f})")
