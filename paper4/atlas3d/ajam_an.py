import numpy as np, jam, ajam
R=np.load('ajamres.npy',allow_pickle=True); Ls=np.load('ajamLs.npy'); nL=len(Ls)
names=R[:,0]; nb=R[:,1].astype(int)
cN=R[:,2].astype(float); uN=R[:,3].astype(float); cT=R[:,4].astype(float); uT=R[:,5].astype(float)
cP=np.array([R[:,6+2*i].astype(float) for i in range(nL)]).T; uP=np.array([R[:,7+2*i].astype(float) for i in range(nL)]).T
o=6+2*nL; cTm=R[:,o].astype(float); cPm=R[:,o+1:o+1+nL].astype(float); cTp=R[:,o+1+nL].astype(float); cPp=R[:,o+2+nL:o+2+2*nL].astype(float)
sig=np.array([float(jam.P20[n][0]) for n in names]); T=np.array([float(jam.P1[n][2]) for n in names])
kap=np.array([float(ajam.A[n][2]) for n in names]); bz=np.array([float(ajam.A[n][1]) for n in names])
chi_pt=cT/nb
def best(m,cP=cP,cT=cT,lab=''):
    t=cP[m].sum(0); dof=(nb[m]-1).sum(); sc=max(t.min()/dof,1); i=t.argmin(); j=slice(max(i-3,0),i+4)
    p=np.polyfit(Ls[j],t[j],2); Lb=-p[1]/2/p[0]; e=np.sqrt(sc/p[0])
    rng=np.random.default_rng(3); idx=np.where(m)[0]
    bs=[Ls[cP[rng.choice(idx,len(idx))].sum(0).argmin()] for _ in range(500)]
    k0=np.argmin(abs(Ls-0.7)); k1=np.argmin(abs(Ls-1.3))
    print('%-38s N=%3d chi2/dof=%.2f  best %.2f +- %.2f  boot 16-84: %.1f-%.1f | dchi2/scale: 0.657 %6.1f  1.33 %6.1f  TC %6.1f'%(lab,m.sum(),sc,Lb,e,*np.percentile(bs,[16,84]),(t[k0]-t.min())/sc,(t[k1]-t.min())/sc,(cT[m].sum()-t.min())/sc))
allm=np.ones(len(names),bool); good=chi_pt<4
best(allm,lab='all 128')
best(good,lab='good fits (chi2/pt<4)')
best(good,cPm,cTm,'good, beta_z-0.1'); best(good,cPp,cTp,'good, beta_z+0.1')
best(good&(kap>0.5),lab='good, fast rotators (kappa>0.5)')
best(good&(kap<=0.5),lab='good, slow/low-kappa')
best(good&(T<-3.5),lab='good, E'); best(good&(T>=-3.5),lab='good, S0')
for lo,hi in [(1.7,2.1),(2.1,2.25),(2.25,2.35),(2.35,2.6)]:
    best(good&(sig>=lo)&(sig<hi),lab='good, logsig %.2f-%.2f'%(lo,hi))
pb=Ls[cP.argmin(1)]; print('per-galaxy best: median %.2f, 16-84 %.1f-%.1f; fraction best<=0.7: %.2f; N vs TC total dchi2 %+.0f'%(np.median(pb[good]),*np.percentile(pb[good],[16,84]),np.mean(pb[good]<=0.7),(cN-cT)[good].sum()))
d=uN-np.array([float(l.split()[5]) if False else 0 for l in names])
