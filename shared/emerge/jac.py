import numpy as np
from scipy.integrate import quad
Z=lambda D:1+D+D**6/729; Q=lambda D:1-1/Z(D)
for D in [2*np.pi, 4*np.pi, 870]: print("Q(%.3g)=%.10f"%(D,Q(D)))
C=quad(lambda D:2*D/Z(D),0,np.inf,limit=200)[0]
print("C=",C,"C/(12 pi^2)=",C/(12*np.pi**2))
# solar system
c=2.998e8; H0=67.4e3/3.0857e22; HL=H0*np.sqrt(0.685); aD=c*HL/(2*np.pi)
print("a_D=",aD)
for name,g in [("Earth",5.93e-3),("Saturn",6.5e-5),("Neptune",6.6e-6),("7000AU",1.2e-10)]:
    D=g/aD; print(name,"D=%.3g"%D,"1-Q=%.3g"%(1/Z(D)))
# galaxy: ratio of bad c^2 lap Q term to good term ~ c^2/(2 v^2)
print("c^2/2v^2 (200km/s)=%.3g"%(c**2/2/(2e5)**2))
# local Rindler horizon minimum D: kappa >> c H_L  -> D >> 2 pi ; galaxy curvature radius
G=6.674e-11; rho=1e-21; L=c/np.sqrt(G*rho); print("L_gal(Mpc)=",L/3.0857e22,"Dmin=",2*np.pi*(c/HL)/L)
