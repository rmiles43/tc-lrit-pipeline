import numpy as np, sys
from scipy.integrate import quad
src=open('lens/wall_ratios.py').read().split('if __name__=="__main__":')[0]
exec(src)
c_kms=2.998e5; Gpc=4.30091e-9   # G in Mpc (km/s)^2/Msun
def Dc(z): return quad(lambda x: c_kms/(H0*E(x)),0,z)[0]          # Mpc
def DA(z): return Dc(z)/(1+z)
def Sigcrit(zl,zs):   # Msun/pc^2
    Dl=DA(zl); Ds=DA(zs); Dls=(Dc(zs)-Dc(zl))/(1+zs)
    return c_kms**2/(4*np.pi*Gpc)*Ds/(Dl*Dls)/1e12
Rb=np.geomspace(30,2000,13); Rm=np.sqrt(Rb[1:]*Rb[:-1])           # kpc
def sigma_bins(zl,Nlens,neff,zs,se=0.26):
    Dl=DA(zl)*1e3   # kpc
    area=np.pi*(Rb[1:]**2-Rb[:-1]**2)/Dl**2*(180/np.pi*60)**2   # arcmin^2 per lens
    return se*Sigcrit(zl,zs)/np.sqrt(np.maximum(Nlens*neff*area,1e-9))
def profiles(zl,fbp,zT=0.062):
    s=setup(zl,fbp=fbp); rw=max(vf_kpc_Gyr*(age(zl)-age(zT)),0.0)
    Mt=tc_wall(s['Mp'],s['Mdm'],rw)[0] if rw>0 else s['Mp']+s['Mdm']
    return dict(TC=dsig(Mt,Rm),MOND=dsig(mond(s['Mp']),Rm),Mp=s['Mp'],rw=rw)
def lcdm_dsig(zl,fbp,lM):
    s=setup(zl,M200=10**lM,fbp=fbp*2e13/10**lM)   # baryon mass held fixed
    return dsig(s['Mp']+s['Mdm'],Rm)
def forecast(Npoor,neff,zs,fbp,zT=0.062,prior=None,label=''):
    zs_=np.linspace(0.01,0.05,9); zc=0.5*(zs_[1:]+zs_[:-1])
    dV=np.array([quad(lambda z: Dc(z)**2/E(z),a,b)[0] for a,b in zip(zs_[:-1],zs_[1:])]); Nz=Npoor*dV/dV.sum()
    lMg=np.linspace(12.6,13.8,25)
    chiL=np.zeros_like(lMg); chiM=0.0; chiTrue=0.0
    for zl,N in zip(zc,Nz):
        P=profiles(zl,fbp,zT); sg=sigma_bins(zl,N,neff,zs)
        chiM+=np.sum(((P['MOND']-P['TC'])/sg)**2)
        for i,lM in enumerate(lMg): chiL[i]+=np.sum(((lcdm_dsig(zl,fbp,lM)-P['TC'])/sg)**2)
    if prior is not None: chiL=chiL+((lMg-np.log10(2e13))/prior)**2
    k=np.argmin(chiL)
    print(f"{label}: N_poor={Npoor} n_eff={neff}/arcmin^2 zs={zs} f_b={fbp}: TC vs LCDM (M200 free{'' if prior is None else f', prior {prior} dex'}): "
          f"Delta chi2 = {chiL[k]:.0f} -> {np.sqrt(chiL[k]):.1f} sigma (best LCDM M200 = 10^{lMg[k]:.2f}); TC vs MOND: {np.sqrt(chiM):.1f} sigma",flush=True)
    return np.sqrt(chiL[k]),np.sqrt(chiM)
if __name__=="__main__":
    for fbp in (0.035,0.005):
        forecast(140,7,0.7,fbp,label='current (KiDS/DES/HSC/UNIONS x eRASS1)')
        forecast(140,7,0.7,fbp,prior=0.15,label='current, richness prior')
        forecast(1000,30,0.9,fbp,label='Euclid/LSST x DESI BGS')
