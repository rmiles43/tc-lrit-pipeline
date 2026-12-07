import numpy as np
G=4.30091e-6; a0=0.862e-10*3.0857e19/1e6
Zf=lambda D:1+D+D**6/729
Dg=np.logspace(-7,5,200001); Yg=(1-1/Zf(Dg))*Dg
def nu(y):
    y=np.maximum(y,1e-12); D=np.exp(np.interp(np.log(y),np.log(Yg),np.log(Dg))); return np.where(D>=2.29,1+0.657/y,D/y)
def hern_proj_frac(X):   # projected mass fraction within R=X*a for Hernquist
    X=np.asarray(X,float)
    F=np.where(X<1,np.arccosh(1/np.minimum(X,0.999999))/np.sqrt(np.abs(1-X**2)+1e-30),np.arccos(1/np.maximum(X,1.000001))/np.sqrt(np.abs(X**2-1)+1e-30))
    return X**2*(F-1)/(1-X**2)
lenses=[('SNL-0',0.034,1.92,6.6,14.3,0.7,7.8,2.28,1.04,0.11),('SNL-1',0.031,1.47,2.0,8.9,0.4,4.3,1.39,1.20,0.13),('SNL-2',0.052,2.23,6.0,11.5,1.2,6.2,2.98,0.94,0.17)]
Yref=1.47
print(' lens   z     M_Ein  TC phantom(proj)  frac | LCDM(EAGLE) frac | alpha: TC-law  LCDM(paper)')
for n,z,RE,Re,ME,eME,Lap,MDM,al,eal in lenses:
    a=Re/1.8153; ME*=1e10; Lap*=1e10; MDM*=1e10
    # stellar mass such that stars + TC phantom (projected) = M_Ein; iterate
    r=np.geomspace(1e-3,400,6000)
    Mst_tot=ME/hern_proj_frac(RE/a)
    for it in range(30):
        Ms3=Mst_tot*r**2/(r+a)**2; gN=G*Ms3/r**2; Mph=(nu(gN/a0)-1)*gN*r**2/G
        rho=np.gradient(Mph,r)/(4*np.pi*r**2)
        inside=r<=RE; M3in=np.interp(RE,r,Mph)
        out=~inside; Mproj=M3in+np.trapezoid((4*np.pi*r**2*rho*(1-np.sqrt(np.clip(1-RE**2/r**2,0,1))))[out],r[out])
        Mst_proj=ME-Mproj; Mst_tot=Mst_proj/hern_proj_frac(RE/a)
    fT=Mproj/ME; aT=Mst_proj/(Yref*Lap); aL=al
    print(' %s %.3f  %5.1f   %5.2fe10        %.3f |   %.3f          |   %.2f        %.2f +- %.2f   (g_N/a0 at R_Ein = %.0f)'%(n,z,ME/1e10,Mproj/1e10,fT,MDM/ME,aT,aL,eal,np.interp(RE,r,gN)/a0))
