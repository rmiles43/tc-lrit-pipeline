import numpy as np, traffic2 as T, v1sim as V
from scipy.integrate import quad
G=T.G; h=0.674; H0=67.4; Om=0.315
def tL(z):  # lookback time, Gyr
    f=lambda x: 1/((1+x)*np.sqrt(Om*(1+x)**3+1-Om))
    return quad(f,0,z)[0]*977.8/H0
def halo(Mh,fb_poor):
    c=10**(0.905-0.101*np.log10(Mh*h/1e12)); R200=(3*Mh/(4*np.pi*200*T.rho_c))**(1/3); rs=R200/c
    m=lambda x: np.log(1+x)-x/(1+x)
    r=np.logspace(-1,np.log10(15000),1500)
    Mnfw=Mh*m(r/rs)/m(c)
    Mb=fb_poor*Mh*(0.5*(r/(r+0.551*10.0))**2 + 0.5*np.minimum(Mnfw/Mh,m(3*c)/m(c)))
    Mdm=T.fc*Mnfw
    Mtc=T.law(G*Mb/r**2)*r**2/G; Mph=np.minimum(Mtc-Mb,T.fc*Mh)      # Eq. (22) cap
    return dict(r=r,Mb=Mb,Mdm=Mdm,Mtc=Mtc,Mph=Mph,R200=R200,Mnfw=Mnfw,Mh=Mh)
def dsig(r,M,R):
    rho=np.gradient(M,r)/(4*np.pi*r**2); out=[]
    for Ri in R:
        u=np.linspace(0,np.sqrt(r[-1]-Ri),3000)[1:]; rr=Ri+u**2
        Sig=2*np.trapezoid(np.interp(rr,r,rho)*rr/np.sqrt(rr+Ri)*2,u)
        # projected mass inside Ri: 3D mass inside Ri + shell contribution
        w=np.where(r>Ri,1-np.sqrt(np.clip(1-(Ri/r)**2,0,1)),1.0); M2=np.trapezoid(np.gradient(M,r)*w,r)
        out.append(M2/(np.pi*Ri**2)-Sig)
    return np.array(out)
R=np.logspace(np.log10(100),np.log10(2000),12); wR=R/np.sum(R)
def ratio(Mpoor,S):
    rich=dsig(S['r'],S['Mnfw'],R)       # gas-rich: full LCDM halo at same M200
    poor=dsig(S['r'],Mpoor,R); return np.sum(wR*poor/rich), poor/rich
if __name__=='__main__':
    for fb in [0.035,0.005]:
        S=halo(2e13,fb)
        inst=S['Mb']+S['Mph']
        rr,_=ratio(inst,S); print('fb=%.3f instant conversion (GD model): ratio %.2f'%(fb,rr))
