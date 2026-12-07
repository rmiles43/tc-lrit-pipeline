import numpy as np, glob, os
exec(open('fit.py').read().split('res=[]; rarpts=[]')[0])
Ys=10**np.arange(np.log10(0.2),np.log10(1.0)+1e-9,0.02)
def prior(Y): return ((np.log10(Y)-np.log10(0.5))/0.1)**2
out=[]
for f in sorted(glob.glob('rot/*.dat')):
    name=os.path.basename(f).replace('_rotmod.dat','')
    t=tab.get(name)
    if t is None or t['Q']==3 or t['inc']<30: continue
    d=np.loadtxt(f); r,v,ev,vg,vd,vb=d[:,0],d[:,1],d[:,2],d[:,3],d[:,4],d[:,5]
    ok=(r>0)&(ev>0); r,v,ev,vg,vd,vb=r[ok],v[ok],ev[ok],vg[ok],vd[ok],vb[ok]
    best={'TC':(np.inf,),'PL':(np.inf,),'CAP':(np.inf,)}
    for Y in Ys:
        vb2=np.sign(vg)*vg**2+Y*vd**2+1.4*Y*vb**2
        gb=np.maximum(vb2,1e-6)/r
        for lab,fn in [('TC',g_tc),('PL',g_pl)]:
            c=np.sum(((np.sqrt(fn(gb)*r)-v)/ev)**2)+prior(Y)
            if c<best[lab][0]: best[lab]=(c,Y)
        Mb_tot=Y*t['L']+1.33*t['MHI']; cap=5.36*Mb_tot
        Mbar_r=gb*r**2/G; Mph=np.minimum((g_tc(gb)-gb)*r**2/G,cap)
        if np.all((g_tc(gb)-gb)*r**2/G<=cap):
            c=np.sum(((np.sqrt(g_tc(gb)*r)-v)/ev)**2)+prior(Y)
            if c<best['CAP'][0]: best['CAP']=(c,Y,np.nan)
            continue
        rr=np.logspace(-2,3,300)
        for lM in np.arange(8.0,13.01,0.1):
            M200=10**lM; Mn=nfwM(rr,M200)
            rconv=np.interp(cap,Mn,rr) if Mn[-1]>cap else 1e9
            left=np.maximum(nfwM(r,M200)-nfwM(np.minimum(r,rconv),M200),0)
            c=np.sum(((np.sqrt(G*(Mbar_r+Mph+left)/r)-v)/ev)**2)+prior(Y)
            if c<best['CAP'][0]: best['CAP']=(c,Y,lM)
    reach=np.any((g_tc(np.maximum(np.sign(vg)*vg**2+best['TC'][1]*vd**2+1.4*best['TC'][1]*vb**2,1e-6)/r)-np.maximum(np.sign(vg)*vg**2+best['TC'][1]*vd**2+1.4*best['TC'][1]*vb**2,1e-6)/r)*r**2/G>5.36*(best['TC'][1]*t['L']+1.33*t['MHI']))
    out.append((name,len(r),best['TC'][0],best['PL'][0],best['CAP'][0],best['CAP'][2] if len(best['CAP'])>2 else np.nan,reach,best['TC'][1],t['Vf'],best['PL'][1]))
o=np.array(out,dtype=object); N=o[:,1].astype(float)
for k,lab,npar in [(2,"TC (Y free)",1),(3,"TC+plateau (Y free)",1),(4,"capacity+leftover NFW (Y, M200 free)",2)]:
    c=o[:,k].astype(float); red=c/np.maximum(N-npar,1)
    print("%-40s chi2=%8.0f  median chi2_red=%.2f  frac<2=%.2f  BIC=%.0f"%(lab,c.sum(),np.median(red),np.mean(red<2),c.sum()+npar*np.sum(np.log(N))))
R=o[o[:,6]==True]
print("\nGalaxies reaching capacity regime: %d"%len(R))
c_tc=R[:,2].astype(float); c_cap=R[:,4].astype(float); Nr=R[:,1].astype(float)
print("  among them: chi2 TC=%.0f, capacity=%.0f ; Delta BIC(cap-TC)=%.0f"%(c_tc.sum(),c_cap.sum(),c_cap.sum()-c_tc.sum()+np.sum(np.log(Nr))))
lm=R[:,5].astype(float); print("  fitted log M200 of leftover halos: median %.1f, at grid edge (>=12.9 or <=8.1): %d"%(np.nanmedian(lm),np.sum((lm>=12.9)|(lm<=8.1))))
# abundance-matching sanity: compare to Vflat-based expectation M200 ~ (Vf/ (0.0..)) use V200~Vf: M200 = V^3/(10 G H0)
H0=0.0674 # km/s/kpc
for row in R[:8]:
    Vf=row[8]; Mexp=Vf**3/(10*G*H0) if Vf>0 else np.nan
    print("   %-12s Vflat=%5.1f  leftover log M200=%.1f  (V200=Vflat would give %.1f)  chi2/N TC=%.1f cap=%.1f"%(row[0],Vf,row[5],np.log10(Mexp) if Mexp==Mexp else np.nan,row[2]/row[1],row[4]/row[1]))
print("plateau vs TC: galaxies improved %d, worse %d"%(np.sum(o[:,3].astype(float)<o[:,2].astype(float)-0.5),np.sum(o[:,3].astype(float)>o[:,2].astype(float)+0.5)))
print("median fitted Y_disk TC=%.2f PL=%.2f"%(np.median(o[:,7].astype(float)),np.median(o[:,9].astype(float))))
