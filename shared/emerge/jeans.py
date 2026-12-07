import numpy as np
from scipy.integrate import cumulative_trapezoid as ctz
G=6.674e-11; Ms=1.989e30; kpc=3.086e19; a0=0.90e-10
Z=lambda D:1+D+D**6/729; Q=lambda D:1-1/Z(D)
Dg=np.logspace(-8,4,40001); X=Q(Dg)*Dg          # X = gN/a0, monotonic
def Dof(x): return np.exp(np.interp(np.log(x),np.log(X),np.log(Dg)))
def g_own(gN): return a0*Dof(gN/a0)
def g_efe(gN,ge):
    g=np.maximum(gN, np.sqrt(gN*a0))      # iterate fixed point
    for _ in range(200):
        g=gN/Q(np.sqrt(g*g+ge*ge)/a0)
    return g
def sigma_jeans(M,a,gfun):
    # Plummer, isotropic; global LOS sigma^2 = int rho sigma_r^2 r^2 / int rho r^2 (beta-independent via virial)
    x=np.logspace(-3,3,4000); r=x*a
    rho=(1+x**2)**-2.5; Mr=M*x**3/(1+x**2)**1.5
    gN=G*Mr/r**2; g=gfun(gN)
    integrand=rho*g
    tail=np.concatenate([ctz(integrand[::-1],-r[::-1],initial=0)[::-1]])
    P=tail  # rho*sigma_r^2
    num=np.trapezoid(P*r**2,r); den=np.trapezoid(rho*r**2,r)
    return np.sqrt(num/den)/1e3
def host_ge(d,Mb,Mtot,rb):
    gN=G*Mb*Ms/(d*kpc)**2
    return g_own(gN) if d<=rb else G*Mtot*Ms/(d*kpc)**2
rows=[]
for line in open('lvdb_mw.txt'):
    n,d,MV,rh,e,s,em,ep=line.strip().split('|'); d,MV,rh,e,s,em,ep=map(float,(d,MV,rh,e,s,em,ep))
    Re=d*np.tan(rh/60*np.pi/180)*np.sqrt(1-e)
    rows.append((n,'MW',d,10**(-0.4*(MV-4.83)),Re,s,em,ep))
m31=[("And I",68,4.1e6,0.672,10.2,1.9),("And II",184,7.8e6,1.176,7.8,1.1),("And III",75,8.6e5,0.479,9.3,1.4),
("And VII",218,9.4e6,0.776,13.0,1.0),("And X",130,9.3e4,0.253,3.9,1.2),("And XIV",162,1.9e5,0.413,5.3,1.0),
("And XV",174,4.9e5,0.222,4.0,1.4),("And XIX",116,4.1e5,1.683,4.7,1.5),("And XXI",135,7.8e5,0.875,4.5,1.1),
("And XXV",90,6.5e5,0.642,3.0,1.2),("And XXIX",188,1.9e5,0.360,5.7,1.2)]
for n,d,L,Re,s,e in m31: rows.append((n,'M31',d,L,Re,s,e,e))
hosts={'MW':(6e10,1.0e12,144),'M31':(1.0e11,1.5e12,200)}
def run(U,verbose=False):
    out=[]
    for n,h,d,L,Re,s,em,ep in rows:
        Mb,Mt,rb=hosts[h]; ge=host_ge(d,Mb,Mt,rb); M=U*L*Ms; a=Re*kpc
        sT=sigma_jeans(M,a,g_own)
        sE=sigma_jeans(M,a,lambda gN:g_efe(gN,ge))
        sN=sigma_jeans(M,a,lambda gN:gN)
        out.append((n,h,d,L,Re,s,em,ep,sT,sE,sN,ge/a0))
    return out
def pull(p,s,em,ep): return (p-s)/(ep if p>s else em)
np.save('dummy',0)
if __name__=="__main__":
    # sanity: deep-MOND isolated estimator
    M=1e5*Ms; a=1*kpc
    print("check deep: jeans %.3f vs (4/81 GMa0)^1/4 %.3f"%(sigma_jeans(M,a,g_own),(4/81*G*M*a0)**0.25/1e3))
    for U in [2]:
        out=run(U)
        print("%-18s %4s %6s %8s %6s | %6s %6s %6s | %6s | %6s %6s"%("name","host","d","L","Re","TC","EFE","Newt","obs","zTC","zEFE"))
        for o in out:
            n,h,d,L,Re,s,em,ep,sT,sE,sN,ge=o
            print("%-18s %4s %6.0f %8.1e %6.3f | %6.2f %6.2f %6.2f | %5.2f | %+6.1f %+6.1f"%(n,h,d,L,Re,sT,sE,sN,s,pull(sT,s,em,ep),pull(sE,s,em,ep)))
