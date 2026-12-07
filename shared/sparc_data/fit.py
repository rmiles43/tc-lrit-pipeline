import numpy as np, glob, os
G=4.30091e-6  # kpc (km/s)^2/Msun
a0=0.90e-10*3.086e19/1e6   # (km/s)^2/kpc
Z=lambda D:1+D+D**6/729; Q=lambda D:1-1/Z(D)
Dg=np.logspace(-9,6,60001); X=Q(Dg)*Dg
def Dof(x): return np.exp(np.interp(np.log(x),np.log(X),np.log(Dg)))
smax=0.65665; Dst=(729/5)**(1/6)
def g_tc(gb): return a0*Dof(np.maximum(gb,1e-30)/a0)
def g_pl(gb):
    g=g_tc(gb); return np.where(g/a0<=Dst,g,gb+smax*a0)
# galaxy table
tab={}
for line in open('6c048959-SPARC_Lelli2016c.mrt').read().splitlines()[98:]:
    p=line.split()
    if len(p)<18: continue
    tab[p[0]]=dict(T=int(p[1]),D=float(p[2]),inc=float(p[5]),L=float(p[7])*1e9,MHI=float(p[13])*1e9,Vf=float(p[15]),Q=int(p[17]))
Yd,Yb=0.5,0.7
rho_c=2.775e11*0.674**2/1e9
def nfwM(r,M200):
    h=0.674; c=10**(0.905-0.101*np.log10(M200/(1e12/h)))
    r200=(3*M200/(4*np.pi*200*rho_c))**(1/3); rs=r200/c
    m=lambda x:np.log(1+x)-x/(1+x); return M200*m(r/rs)/m(c)
res=[]; rarpts=[]
for f in sorted(glob.glob('rot/*.dat')):
    name=os.path.basename(f).replace('_rotmod.dat','')
    t=tab.get(name)
    if t is None or t['Q']==3 or t['inc']<30: continue
    d=np.loadtxt(f); r,v,ev,vg,vd,vb=d[:,0],d[:,1],d[:,2],d[:,3],d[:,4],d[:,5]
    ok=(r>0)&(ev>0); r,v,ev,vg,vd,vb=r[ok],v[ok],ev[ok],vg[ok],vd[ok],vb[ok]
    vb2=np.sign(vg)*vg**2+Yd*vd**2+Yb*vb**2
    gb=np.maximum(vb2,1e-6)/r
    Mb_tot=Yd*t['L']+1.33*t['MHI']   # (bulge folded in approx)
    v_tc=np.sqrt(g_tc(gb)*r); v_pl=np.sqrt(g_pl(gb)*r)
    # capacity + leftover NFW
    Mbar_r=gb*r**2/G
    Mph_tc=(g_tc(gb)-gb)*r**2/G
    cap=5.36*Mb_tot
    Mph=np.minimum(Mph_tc,cap)
    best=(np.inf,None)
    for lM in np.arange(8.0,13.01,0.05):
        M200=10**lM
        # inner droplets converted first: r_conv where NFW(<r)=cap
        rr=np.logspace(-2,3,400); Mn=nfwM(rr,M200)
        rconv=np.interp(cap,Mn,rr) if Mn[-1]>cap else 1e9
        left=np.maximum(nfwM(r,M200)-nfwM(np.minimum(r,rconv),M200),0)
        vc=np.sqrt(G*(Mbar_r+Mph+left)/r)
        c2=np.sum(((vc-v)/ev)**2)
        if c2<best[0]: best=(c2,lM,vc)
    n=len(r)
    c_tc=np.sum(((v_tc-v)/ev)**2); c_pl=np.sum(((v_pl-v)/ev)**2)
    # how far past capacity radius does the curve go?
    beyond=np.mean(Mph_tc>cap)
    res.append((name,n,c_tc,c_pl,best[0],best[1],beyond,Mb_tot))
    for i in range(n): rarpts.append((gb[i],v[i]**2/r[i],ev[i],v_tc[i]**2/r[i],v_pl[i]**2/r[i],best[2][i]**2/r[i],Mph_tc[i]>cap))
res=np.array(res,dtype=object); P=np.array(rarpts,dtype=float)
np.save('res.npy',res,allow_pickle=True); np.save('rar.npy',P)
N=res[:,1].astype(float)
for k,lab in [(2,"TC"),(3,"TC+plateau"),(4,"capacity+leftover NFW (1 free param)")]:
    c=res[:,k].astype(float); dof=N-(1 if k==4 else 0)
    red=c/np.maximum(dof,1)
    print("%-38s total chi2=%9.0f  median chi2_red=%.2f  frac(chi2_red<2)=%.2f"%(lab,c.sum(),np.median(red),np.mean(red<2)))
print("galaxies:",len(res)," points:",len(P))
print("galaxies whose curves reach the capacity regime: %d (median fraction of points beyond = %.2f among them)"%(np.sum(res[:,6].astype(float)>0),np.median(res[res[:,6].astype(float)>0][:,6].astype(float))))
# RAR residuals by g_bar bin (dex)
gb=P[:,0]*1e6/3.086e19
bins=[-12.5,-11.58,-11,-10.5,-10,-9.5,-9,-8]
print("\n log g_bar bin      N   <log gobs-gTC>  <-gPL>   <-gCap>  (dex, median)")
for lo,hi in zip(bins[:-1],bins[1:]):
    m=(np.log10(gb)>=lo)&(np.log10(gb)<hi)
    if m.sum()==0: continue
    f=lambda j:np.median(np.log10(P[m,1])-np.log10(P[m,j]))
    print(" [%6.2f,%6.2f) %5d   %+7.3f   %+7.3f   %+7.3f"%(lo,hi,m.sum(),f(3),f(4),f(5)))
