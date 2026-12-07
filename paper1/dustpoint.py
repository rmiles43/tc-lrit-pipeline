import numpy as np
from scipy.optimize import brentq
Z=lambda D:1+D+D**6/729; Zp=lambda D:1+6*D**5/729; Zpp=lambda D:30*D**4/729
L=lambda D:np.log(Z(D)); Lp=lambda D:Zp(D)/Z(D); Lpp=lambda D:Zpp(D)/Z(D)-(Zp(D)/Z(D))**2
# tangency: ln Z(D) = D Lp(D)
f=lambda D: L(D)-D*Lp(D)
D0=brentq(f,3,20); mu=Lp(D0); print("D0=%.4f mu=%.5f lnZ=%.4f"%(D0,mu,L(D0)))
print("Lpp(D0)=%.5e (sign gives stability)"%Lpp(D0))
# P = -M4[lnZ - mu D]; P_D = -M4[Lp - mu]; rho = D P_D - P
# near D0: dD = D-D0: P_D ~ -M4 Lpp dD ; rho ~ -M4 D0 Lpp dD ; P ~ -M4*0.5*Lpp dD^2... check
for dD in (1e-2,1e-3):
    D=D0+dD; P=-(L(D)-mu*D); PD=-(Lp(D)-mu); rho=D*PD-P
    PDD=-Lpp(D); cs2=PD/(D*PDD); print("dD=%g rho=%.3e P=%.3e w=%.3e cs2=%.3e"%(dD,rho,P,P/rho,cs2))
# sign: rho>0 needs dD with -Lpp*dD>0
# Route B: mu != tangency: attractor D* where Lp=mu; rho_L = -P(D*) = M4[ L(D*) - mu D*]
print("Route B: mu, D*, ln Z - mu D* (=rho_L/M4), Lpp(D*)")
for m in (0.70,0.72,0.7387,0.76,0.80,0.9,1.0):
    try:
        Ds=brentq(lambda D:Lp(D)-m,2.5,40)
        print(" mu=%.4f D*=%.3f rhoL/M4=%+.4f Lpp=%+.4f"%(m,Ds,L(Ds)-m*Ds,Lpp(Ds)))
    except Exception as e: print(m,e)
# Lp shape: find max/min of Lp
Ds=np.linspace(0.1,30,3000); print("Lp range: min %.3f at %.2f, max %.3f at %.2f"%(Lp(Ds).min(),Ds[Lp(Ds).argmin()],Lp(Ds).max(),Ds[Lp(Ds).argmax()]))
