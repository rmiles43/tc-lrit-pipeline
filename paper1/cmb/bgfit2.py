# Background test of the TC temporal function: plate with w(a) = w0 a^-3 (w = c_s^2/2 = dD/2D0, dD ~ a^-3).
# Data: Planck 2018 distance priors (Chen, Huang & Wang 2019) + DESI DR2 BAO (Table IV). Flat, N_eff = 3.046.
import numpy as np
from scipy.integrate import quad, cumulative_trapezoid
from scipy.optimize import minimize
c=299792.458; Tcmb=2.7255
og=2.469e-5*(Tcmb/2.7255)**4; onu=og*0.2271*3.046; orad=og+onu   # omega_gamma h^2, omega_rad h^2 (massless nu)
xp=np.array([1.7502,301.471,0.02236]); sg=np.array([0.0046,0.0895,0.00015])
Cr=np.array([[1,0.46,-0.66],[0.46,1,-0.33],[-0.66,-0.33,1]]); Ci=np.linalg.inv(Cr*np.outer(sg,sg))
bao=[(0.295,'V',7.942,0.075,None,None,None),(0.510,'MH',13.588,0.167,21.863,0.425,-0.459),(0.706,'MH',17.351,0.177,19.455,0.330,-0.404),
     (0.934,'MH',21.576,0.152,17.641,0.193,-0.416),(1.321,'MH',27.601,0.318,14.176,0.221,-0.434),(1.484,'MH',30.512,0.760,12.817,0.516,-0.500),
     (2.330,'MH',38.988,0.531,8.632,0.101,-0.431)]
def model(wb,wc,h,w0):
    H0=100*h; om_l=h**2-wb-wc-orad
    ac=(3*w0)**(1/3) if w0>0 else 0.0
    def rho_c(a):
        if a>=ac: return wc/a**3*np.exp(w0*(a**-3-1))
        return wc/ac**3*np.exp(w0*(ac**-3-1))*(ac/a)**4      # radiation-like before w reaches 1/3
    def E2(a): return (orad/a**4+wb/a**3+rho_c(a)+om_l)/h**2
    def Hz(z): return H0*np.sqrt(E2(1/(1+z)))
    # z_* (Hu & Sugiyama 1996), z_d (Eisenstein & Hu 1998), with omega_m including the plate today
    wm=wb+wc
    g1=0.0783*wb**-0.238/(1+39.5*wb**0.763); g2=0.560/(1+21.1*wb**1.81)
    zs=1048*(1+0.00124*wb**-0.738)*(1+g1*wm**g2)
    b1=0.313*wm**-0.419*(1+0.607*wm**0.674); b2=0.238*wm**0.223
    zd=1291*wm**0.251/(1+0.659*wm**0.828)*(1+b1*wb**b2)
    def rs(z):  # comoving sound horizon
        f=lambda a: c/(a**2*100*np.sqrt(E2(a))*h)/np.sqrt(3*(1+3*wb/(4*og)*a))
        return quad(f,1e-8,1/(1+z),limit=200)[0]
    DM=lambda z: quad(lambda x: c/Hz(x),0,z,limit=200)[0]
    return Hz,DM,rs,zs,zd,wm
def chi2(p,verbose=False):
    wb,wc,h,w0=p
    if w0<0 or h<0.5 or h>0.9: return 1e9
    Hz,DM,rs,zs,zd,wm=model(wb,wc,h,w0)
    dms=DM(zs); R=np.sqrt(wm)*100/c*dms; lA=np.pi*dms/rs(zs)
    d=np.array([R,lA,wb])-xp; c1=d@Ci@d
    rd=rs(zd)*147.09/149.69 if False else 55.154*np.exp(-72.3*(0.0006)**2)/((wb+wc)**0.25351*wb**0.12807); c2=0.0
    for z,t,m1,e1,m2,e2,rho in bao:
        if t=='V':
            dv=(z*DM(z)**2*c/Hz(z))**(1/3)/rd; c2+=((dv-m1)/e1)**2
        else:
            v=np.array([DM(z)/rd-m1,c/Hz(z)/rd-m2]); C=np.array([[e1**2,rho*e1*e2],[rho*e1*e2,e2**2]]); c2+=v@np.linalg.solve(C,v)
    if verbose: print(f"  R={R:.4f} lA={lA:.3f} rd={rd:.2f} Mpc  chi2 CMB={c1:.2f} BAO={c2:.2f}")
    return c1+c2
p0=[0.02236,0.1200,0.675,0.0]
best=minimize(lambda q: chi2([q[0],q[1],q[2],0.0]),p0[:3],method='Nelder-Mead',options={'xatol':1e-7,'fatol':1e-4,'maxiter':4000})
print(f"LCDM (w0=0): chi2={best.fun:.2f} wb={best.x[0]:.5f} wc={best.x[1]:.4f} h={best.x[2]:.4f} Om={(best.x[0]+best.x[1]+orad)/best.x[2]**2:.4f}")
chi2([*best.x,0.0],verbose=True)
# profile in w0 (today's plate w); dchi2 = 4 marks 2 sigma
for w0 in (1.3e-13,1.6e-13,2e-13):
    r=minimize(lambda q: chi2([q[0],q[1],q[2],w0]),best.x,method='Nelder-Mead',options={'xatol':1e-7,'fatol':1e-4,'maxiter':3000})
    print(f"w0={w0:.0e}: chi2={r.fun:.2f} (d={r.fun-best.fun:+.2f})  w at z*: {w0*1090**3:.1e}")
