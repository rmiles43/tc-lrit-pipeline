"""TC-LRIT II, Section 10 and Appendix C: why halo scatter helps ΛCDM more than TC. For each galaxy, the response of the predicted
dispersion to its halo mass, d ln sigma / d log10 M_peak (finite difference over +-0.2 dex about the median halo at
the slope-2.4 relation, each model at its own best normalization for 0.6 dex scatter), and the range of sigma that
a +-2 sigma spread in halo mass (+-0.5 dex at 0.6 dex in M*) allows. Check: the same with +-0.1 dex steps."""
import os, sys, numpy as np
sys.argv=['x','2.4','7']
exec(open('/home/claude/work/pipeline/paper4/satellites/smhm_scatter.py').read().split("Lf=np.array")[0])
def lever(A,mode,step):
    out=[]
    for n,h,d,L,Re,s,em,ep in SAT+FLD:
        m0=10+np.log10(2*L/A)/ALPHA
        lo,hi=predict(n,h,d,L,Re,10**(m0-step),mode),predict(n,h,d,L,Re,10**(m0+step),mode)
        p0=predict(n,h,d,L,Re,10**m0,mode); pl,ph=predict(n,h,d,L,Re,10**(m0-0.5),mode),predict(n,h,d,L,Re,10**(m0+0.5),mode)
        out.append((n,np.log(hi/lo)/(2*step),p0/s,pl/s,ph/s,L))
    return out
for mode,A in (('LCDM',1e8),('surv',1e8)):
    for step in (0.2,0.1):
        o=lever(A,mode,step); sl=np.array([x[1] for x in o]); L=np.array([x[5] for x in o])
        print(f"{'ΛCDM' if mode=='LCDM' else 'TC  '} step {step}: median slope {np.median(sl):.3f}; fraction with slope < 0.02 (halo-blind) {np.mean(sl<0.02):.2f}; faint (L<1e6) median {np.median(sl[L<1e6]):.3f}, bright {np.median(sl[L>=1e6]):.3f}")
    o=lever(A,mode,0.2)
    over=[x for x in o if x[3]>1.15]   # overpredicted even with a halo 0.5 dex lighter
    print(f"   overpredicted by >15% even with a halo 0.5 dex lighter: {len(over)} ({', '.join(x[0] for x in over[:8])})")
    for nm in ('IC 1613','Leo A','Eridanus II','Phoenix','Tucana'):
        x=[y for y in o if y[0]==nm][0]; print(f"   {nm:12s} pred/obs at -0.5 / median / +0.5 dex halo: {x[3]:.2f} / {x[2]:.2f} / {x[4]:.2f}")
# Where the extra gain comes from: per-galaxy change of -2 ln L from no scatter (each model's own best A) to 0.6 dex (A = 1e8)
def per(A,sig,mode,g):
    n,h,d,L,Re,s,em,ep=g; m0=10+np.log10(2*L/A)/ALPHA; sm=sig/ALPHA; mu=m0-0.9*np.log(10)*sm**2
    ms=mu+sm*xh if sig>0 else np.array([m0]); ww=wh if sig>0 else np.array([1.0])
    pr=np.array([predict(n,h,d,L,Re,10**m,mode) for m in ms])
    return -2*np.log(max(np.sum(ww*np.exp(-0.5*np.array([J.pull(p,s,em,ep) for p in pr])**2)),1e-300)), predict(n,h,d,L,Re,10**m0,mode)/s
print("\nGain from scatter (no scatter -> 0.6 dex), split by whether the galaxy is over- or under-predicted without scatter:")
for mode,A0 in (('LCDM',1e9),('surv',5.6e8)):
    gains={'over':0.0,'under':0.0}; cnt={'over':0,'under':0}; floor=0.0
    for g in SAT+FLD:
        c0,r0=per(A0,0.0,mode,g); c6,_=per(1e8,0.6,mode,g)
        k='over' if r0>1 else 'under'; gains[k]+=c0-c6; cnt[k]+=1
        if mode=='surv' and k=='over' and predict(*g[:5],10**(10+np.log10(2*g[3]/1e8)/ALPHA-0.5),'TC')/g[5]>1.0: floor+=c0-c6
    print(f"   {'ΛCDM' if mode=='LCDM' else 'TC  '}: over-predicted {cnt['over']} galaxies gain {gains['over']:.0f}; under-predicted {cnt['under']} gain {gains['under']:.0f}"
          +(f"; of the over-predicted gain, {floor:.0f} from galaxies whose TC-alone floor already exceeds the data" if mode=='surv' else ''))
# For the galaxies both models under-predict at the median halo (A = 1e8): how far up the halo-mass distribution each
# model must go to reach the measured dispersion (dex above the median; the 0.6-dex scatter in M* gives 0.25 dex in M_peak)
from scipy.optimize import brentq
print("\nHalo offset needed to reach the data, galaxies under-predicted by both models at the median halo (A = 1e8):")
offs={'LCDM':[],'surv':[]}; tcfloor=0
for g in SAT+FLD:
    n,h,d,L,Re,s,em,ep=g; m0=10+np.log10(2*L/1e8)/ALPHA
    if predict(n,h,d,L,Re,10**m0,'LCDM')>=s or predict(n,h,d,L,Re,10**m0,'surv')>=s: continue
    for mode in offs:
        f=lambda dm: predict(n,h,d,L,Re,10**(m0+dm),mode)-s
        try: offs[mode].append(brentq(f,0,2.5))
        except ValueError: offs[mode].append(2.5)
a,b=np.array(offs['LCDM']),np.array(offs['surv'])
print(f"   {len(a)} galaxies: median offset ΛCDM {np.median(a):.2f} dex, TC {np.median(b):.2f} dex; TC needs more in {np.mean(b>a+0.02):.0%} of them")
print(f"   in units of the halo-mass spread (0.25 dex): ΛCDM {np.median(a)/0.25:.1f}, TC {np.median(b)/0.25:.1f}")
# Which galaxies carry TC's excess at 0.6 dex (both models at A = 1e8)?
print("\nPer-galaxy excess of TC over ΛCDM at 0.6 dex, A = 1e8 (-2 ln L):")
rows_=[]
for g in SAT+FLD:
    n,h,d,L,Re,s,em,ep=g; m0=10+np.log10(2*L/1e8)/ALPHA
    cT,_=per(1e8,0.6,'surv',g); cL,_=per(1e8,0.6,'LCDM',g)
    tcal=predict(n,h,d,L,Re,10**m0,'TC')/s
    lo=[predict(n,h,d,L,Re,10**(m0+dm),'surv')/s for dm in (-0.5,0,0.5)]; ll=[predict(n,h,d,L,Re,10**(m0+dm),'LCDM')/s for dm in (-0.5,0,0.5)]
    rows_.append((cT-cL,n,L,tcal,lo,ll))
rows_.sort(key=lambda r:-r[0]); tot=sum(r[0] for r in rows_)
print(f"   total excess {tot:.0f} over {len(rows_)} galaxies")
cls={'floor above data (TC alone > obs)':0,'needs more mass':0,'other':0}
for ex,n,L,tcal,lo,ll in rows_:
    k='floor above data (TC alone > obs)' if tcal>1.0 else ('needs more mass' if lo[1]<1 else 'other'); cls[k]+=ex
for k,v in cls.items(): print(f"   {k}: {v:+.0f}")
for ex,n,L,tcal,lo,ll in rows_[:10]:
    print(f"   {n:14s} L={L:8.1e} excess {ex:+6.1f}; TC alone {tcal:.2f}; TC at -0.5/0/+0.5 dex {lo[0]:.2f}/{lo[1]:.2f}/{lo[2]:.2f}; ΛCDM {ll[0]:.2f}/{ll[1]:.2f}/{ll[2]:.2f}")
