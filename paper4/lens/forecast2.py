import numpy as np, sys
sys.argv=['x']
exec(open('lens/forecast.py').read().rsplit('if __name__=="__main__":',1)[0])
exec(open('lens/lss.py').read())
def forecast2(Npoor,neff,zs_src,fbp,boost=1.0,Rmax=2000,label='',prior=None):
    zs_=np.linspace(0.01,0.05,9); zc=0.5*(zs_[1:]+zs_[:-1])
    dV=np.array([quad(lambda z: Dc(z)**2/E(z),a,b)[0] for a,b in zip(zs_[:-1],zs_[1:])]); Nz=Npoor*dV/dV.sum()
    lMg=np.linspace(12.6,13.8,25); chiL=np.zeros_like(lMg); chiM=0; chiL0=np.zeros_like(lMg)
    sel=Rm<=Rmax
    for zl,N in zip(zc,Nz):
        P=profiles(zl,fbp); Sc=Sigcrit(zl,zs_src); Dl=DA(zl)*1e3
        th=Rb/Dl; Cl=cov_annuli(th,zs_src,boost)*Sc**2       # (Msun/pc^2)^2 per lens
        sh=sigma_bins(zl,1.0,neff,zs_src)**2                  # per-lens shape variance
        C=(np.diag(sh)+Cl)/N; C0=np.diag(sh)/N
        C=C[np.ix_(sel,sel)]; C0=C0[np.ix_(sel,sel)]; Ci=np.linalg.inv(C); C0i=np.linalg.inv(C0)
        d=(P['MOND']-P['TC'])[sel]; chiM+=d@Ci@d
        for i,lM in enumerate(lMg):
            d=(lcdm_dsig(zl,fbp,lM)-P['TC'])[sel]; chiL[i]+=d@Ci@d; chiL0[i]+=d@C0i@d
    if prior is not None: chiL+=((lMg-np.log10(2e13))/prior)**2; chiL0+=((lMg-np.log10(2e13))/prior)**2
    print(f"{label} f_b={fbp} boost={boost} R<={Rmax}: TC vs LCDM {np.sqrt(chiL.min()):.1f} sigma (shape only {np.sqrt(chiL0.min()):.1f}); TC vs MOND {np.sqrt(chiM):.1f} sigma",flush=True)
for fbp in (0.035,0.005):
    for b in (1.0,3.0):
        forecast2(140,7,0.7,fbp,b,label='current')
        forecast2(1000,30,0.9,fbp,b,label='Euclid/LSST')
    forecast2(140,7,0.7,fbp,1.0,Rmax=700,label='current')
