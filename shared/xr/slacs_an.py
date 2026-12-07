import numpy as np
R=np.load('slacs_grid.npy',allow_pickle=True); Ls,ds=np.load('slacs_axes.npy',allow_pickle=True); Ls=Ls.astype(float); ds=ds.astype(float)
C=np.array([r[1] for r in R]); out=np.array([r[2] for r in R]); lc=np.array([r[3] for r in R])
def stack(m,lab):
    prof=C[m].min(2).sum(0); dof=m.sum()-1; sc=max(prof.min()/dof,1); i=prof.argmin()
    j=slice(max(i-2,0),i+3); p=np.polyfit(Ls[j],prof[j],2); Lb=-p[1]/2/p[0] if p[0]>0 else Ls[i]; e=np.sqrt(sc/p[0]) if p[0]>0 else np.nan
    # 1-sigma interval from profile (dchi2=sc)
    fine=np.linspace(0,6,601); pf=np.interp(fine,Ls,prof); ok=fine[pf<=pf.min()+sc]
    dbest=ds[C[m][:,i,:].argmin(1)]
    print('%-26s N=%2d  L = %.2f (68%%: %.1f-%.1f) chi2/dof %.2f | delta at best L: median %+.2f | dchi2 TC %.1f, 0.4 %.1f, 1.2 %.1f, 2.0 %.1f'%(lab,m.sum(),Ls[i],ok.min(),ok.max(),sc,np.median(dbest),*( (prof[k]-prof.min())/sc for k in [0,1,3,5])))
stack(np.ones(len(C),bool),'all 59'); stack(out==0,'no outliers (53)')
for lo,hi in [(10,11.3),(11.3,11.5),(11.5,12)]: stack((lc>=lo)&(lc<hi)&(out==0),'logM*Chab %.1f-%.1f'%(lo,hi))
for d0,lab in [(0.0,'Chabrier'),(0.25,'Salpeter')]:
    j=np.argmin(abs(ds-d0)); prof=C[out==0][:,:,j].sum(0); print('fixed %-9s: best L %.1f  chi2/dof %.1f  (TC chi2/dof %.1f)'%(lab,Ls[prof.argmin()],prof.min()/52,prof[0]/52))
