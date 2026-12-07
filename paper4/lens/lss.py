import numpy as np
from scipy.integrate import quad, simpson
from scipy.special import jv
H0=67.4; h=H0/100; Om=0.315; Ob=0.049; ns=0.965; s8=0.811; c=2.998e5
E=lambda z: np.sqrt(Om*(1+z)**3+1-Om)
def chi(z): return quad(lambda x: c/(H0*E(x)),0,z)[0]
def T_EH(k):   # no-wiggle Eisenstein-Hu, k in 1/Mpc
    th=2.7255/2.7; om=Om*h*h; ob=Ob*h*h
    s=44.5*np.log(9.83/om)/np.sqrt(1+10*ob**0.75); aG=1-0.328*np.log(431*om)*ob/om+0.38*np.log(22.3*om)*(ob/om)**2
    G=Om*h*(aG+(1-aG)/(1+(0.43*k*s)**4)); q=k*th**2/G/h
    L=np.log(2*np.e+1.8*q); C=14.2+731/(1+62.5*q); return L/(L+C*q*q)
def Plin0(k):
    P=k**ns*T_EH(k)**2
    kk=np.geomspace(1e-4,50,4000); W=lambda x: 3*(np.sin(x)-x*np.cos(x))/x**3
    s2=simpson(kk**ns*T_EH(kk)**2*W(kk*8/h)**2*kk**2/(2*np.pi**2),x=kk); return P*s8**2/s2
def D(z):   # growth (approx)
    om=Om*(1+z)**3/E(z)**2; ol=1-om; g=2.5*om/(om**(4/7)-ol+(1+om/2)*(1+ol/70))
    om0=Om; ol0=1-Om; g0=2.5*om0/(om0**(4/7)-ol0+(1+om0/2)*(1+ol0/70)); return g/g0/(1+z)
def Ckk(ell,zs,boost=1.0):
    cs=chi(zs); zz=np.linspace(0.001,zs*0.999,120); ch=np.array([chi(z) for z in zz])
    w=1.5*Om*(H0/c)**2*(1+zz)*ch*(cs-ch)/cs
    out=[]
    for l in ell:
        k=(l+0.5)/ch; P=Plin0(k)*D(zz)**2*(1+boost*(k/0.3)**1.3*(k>0.05))
        out.append(simpson(w**2/ch**2*P*c/(H0*E(zz)),x=zz))
    return np.array(out)
def cov_annuli(th_edges,zs,boost=1.0):  # tangential-shear covariance between annuli (radians)
    ell=np.geomspace(5,3e4,600); C=Ckk(ell,zs,boost)
    def g(t1,t2):
        tt=np.linspace(t1,t2,60); return np.array([simpson(jv(2,l*tt)*tt,x=tt) for l in ell])*2/(t2**2-t1**2)
    G=[g(a,b) for a,b in zip(th_edges[:-1],th_edges[1:])]
    n=len(G); M=np.zeros((n,n))
    for i in range(n):
        for j in range(i,n): M[i,j]=M[j,i]=simpson(ell*C*G[i]*G[j],x=ell)/(2*np.pi)
    return M
