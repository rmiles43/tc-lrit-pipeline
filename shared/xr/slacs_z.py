import numpy as np, slacs_pre as SP
zl={}
for l in open('/dev/stdin'): 
    p=l.split()
    if len(p)==2: zl[p[0].replace('SDSS','')]=float(p[1])
G=np.load('slacs_grid.npy',allow_pickle=True); Ls,ds=np.load('slacs_axes.npy',allow_pickle=True)
rows={r[0]:r for r in [l.split() for l in open('slacs.txt')]}
names=[g[0] for g in G if not g[2]]
CT={g[0]:np.interp(SP_ds:=np.arange(-0.3,0.61,0.02),ds,g[1][0]) for g in G if not g[2]}   # TC law, on LCDM d-grid
dsP=np.arange(-0.3,0.61,0.02)
CL={c:{} for c in (False,True)}
for n in names:
    name,Re,sig,lc,ls,fc,fs,gam,outl=rows[n]; Re=float(Re); sig=float(sig); lc=float(lc); fc=float(fc); M2obs=10**lc*0.320/(1-fc)
    for c in (False,True):
        C=[]
        for d in dsP:
            M2,s,Mh=SP.predict(10**(lc+d),10**lc,Re,c)
            C.append(((np.log10(M2/M2obs))/0.025)**2+((np.log10(s/sig))/0.025)**2)
        CL[c][n]=np.array(C)
z=np.array([zl.get(n,np.nan) for n in names]); print('lenses with z:',np.isfinite(z).sum(),'of',len(names),' z range %.3f-%.3f median %.3f'%(np.nanmin(z),np.nanmax(z),np.nanmedian(z)))
bins=[(0.0,0.12),(0.12,0.20),(0.20,0.27),(0.27,0.6)]
def common(sub,Cdict):
    tot=sum(Cdict[n] for n in sub); i=tot.argmin(); return tot[i],dsP[i]
print('\n z bin         N   TC chi2 (common IMF d)   LCDM no-contraction   LCDM contracted   TC better in (per-lens best IMF)')
for lo,hi in bins+[(0,1)]:
    sub=[n for n,zz in zip(names,z) if lo<=zz<hi]
    t=common(sub,CT); l0=common(sub,CL[False]); l1=common(sub,CL[True])
    frac=np.mean([CT[n].min()<min(CL[False][n].min(),CL[True][n].min()) for n in sub])
    print(' %.2f-%.2f   %3d   %6.1f (%+.2f)          %6.1f (%+.2f)       %6.1f (%+.2f)        %.2f'%(lo,hi,len(sub),*t,*l0,*l1,frac))
# trend: per-lens Delta chi2 (LCDM_best - TC) at each lens's own best IMF, vs z
dc=np.array([min(CL[False][n].min(),CL[True][n].min())-CT[n].min() for n in names])
from scipy.stats import spearmanr
print('\nper-lens dchi2(LCDM-TC) vs z: Spearman %.2f (p=%.2f); median dchi2 in z<0.15: %.1f, z>0.25: %.1f'%(*spearmanr(z,dc),np.median(dc[z<0.15]),np.median(dc[z>0.25])))
# common-IMF per-lens contributions (more relevant to the totals)
tT,dT=common(names,CT); tL,dL=common(names,CL[False])
cT=np.array([np.interp(dT,dsP,CT[n]) for n in names]); cL=np.array([np.interp(dL,dsP,CL[False][n]) for n in names])
print('common-IMF per-lens (LCDM-TC) vs z: Spearman %.2f (p=%.2f)'%spearmanr(z,cL-cT))
np.save('slacs_z.npy',dict(names=names,z=z,CT=CT,CL=CL,ds=dsP),allow_pickle=True)
