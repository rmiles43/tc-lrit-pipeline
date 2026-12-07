"""SLACS as pre-switch lenses: Sersic stars (IMF free, d = dex vs Chabrier) + NFW halo
(Moster+13 SMHM at z=0.2, Dutton & Maccio 14 c(M,z)), with/without Blumenthal contraction.
Fit lensing mass in Re/2 and sigma in Re/2 with 0.025 dex errors each (as slacs_fit.py)."""
import numpy as np, slacs
from scipy.optimize import brentq
G=4.30091e-6; x=slacs.x; m3=slacs.m3; z=0.2; h=0.674; cfac=1.0
Hz=67.4*np.sqrt(0.315*(1+z)**3+0.685)/1e3        # km/s/kpc
rho_c=3*Hz**2/(8*np.pi*G)
def moster_Mh(Ms):                                 # invert Moster+13 at z~0.2
    M10,M11,N10,N11,b10,b11,g10,g11=11.590,1.195,0.0351,-0.0247,1.376,-0.826,0.608,0.329
    a=z/(1+z); M1=10**(M10+M11*a); N=N10+N11*a; b=b10+b11*a; g=g10+g11*a
    f=lambda lM: np.log10(2*N*10**lM/((10**lM/M1)**-b+(10**lM/M1)**g))-np.log10(Ms)
    return 10**brentq(f,10.5,15.5)
def halo_M(r,Mh,Mb_of_r,contract,cf=1.0):
    c=cf*10**(0.520+(0.905-0.520)*np.exp(-0.617*z**1.21)+(-0.101+0.026*z)*np.log10(Mh*h/1e12))
    R200=(3*Mh/(4*np.pi*200*rho_c))**(1/3); rs=R200/c; m=lambda y: np.log(1+y)-y/(1+y)
    fdm=1-0.157
    Mdm=lambda rr: fdm*Mh*m(rr/rs)/m(c)
    if not contract: return Mdm(r)
    rf=np.array([brentq(lambda xf: xf*(Mb_of_r(xf)+Mdm(ri))-ri*Mdm(ri)/fdm,1e-9,ri*5+1) for ri in r])
    return np.interp(r,rf,Mdm(r))
def predict(Ms_true,Ms_ch,Re,contract,Mh=None,cf=1.0):
    r=x*Re; Mst=Ms_true*m3
    Mb=lambda rr: Ms_true*np.interp(rr/Re,x,m3)
    Mh=Mh if Mh is not None else moster_Mh(Ms_ch); Md=halo_M(r,Mh,Mb,contract,cf)
    M3=Mst+Md; g=G*M3/r**2
    M2=slacs.proj_frac_from3d(M3,slacs.Rap)
    lnu=slacs.rho; integ=lnu*g*r
    c=np.concatenate([[0],np.cumsum(0.5*(integ[1:]+integ[:-1])*np.diff(np.log(r)))]); P=c[-1]-c
    Rg=np.logspace(-3,np.log10(slacs.Rap),60)*Re; num=[];den=[]
    for R in Rg:
        u=np.linspace(0,np.sqrt(r[-1]-R),500)[1:]; rr=R+u**2; f=2*rr/np.sqrt(rr+R)
        num.append(2*np.trapezoid(np.interp(rr,r,P)*f,u)); den.append(2*np.trapezoid(np.interp(rr,r,lnu)*f,u))
    s2=np.trapezoid(np.array(num)*Rg,Rg)/np.trapezoid(np.array(den)*Rg,Rg)
    return M2,np.sqrt(s2),Mh
if __name__=='__main__':
    rows=[l.split() for l in open('slacs.txt')]
    ds=np.arange(-0.3,0.61,0.02); res={}
    for contract in [False,True]:
        best=[]; Ctot=np.zeros(len(ds))
        for r in rows:
            name,Re,sig,lc,ls,fc,fs,gam,outl=r
            if int(outl): continue
            Re=float(Re); sig=float(sig); lc=float(lc); fc=float(fc)
            M2obs=10**lc*0.320/(1-fc)
            C=[]
            for d in ds:
                M2,s,Mh=predict(10**(lc+d),10**lc,Re,contract)
                C.append(((np.log10(M2/M2obs))/0.025)**2+((np.log10(s/sig))/0.025)**2)
            C=np.array(C); Ctot+=C; best.append((name,ds[C.argmin()],C.min()))
        b=np.array([x[1] for x in best]); cm=np.array([x[2] for x in best])
        i=Ctot.argmin()
        res[contract]=(best,Ctot)
        print('contract=%s  n=%d  common IMF d=%+.2f dex (chi2 %.0f)  per-lens d median %+.2f 16-84 %+.2f..%+.2f  per-lens chi2min median %.2f'%(
            contract,len(b),ds[i],Ctot[i],np.median(b),*np.percentile(b,[16,84]),np.median(cm)))
    np.save('slacs_pre.npy',np.array([res],dtype=object),allow_pickle=True)
