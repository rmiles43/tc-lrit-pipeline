import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
c=299792.458; h=0.6736; H0=100*h
Ob=0.02237/h**2; Oc=0.1200/h**2; Om=Ob+Oc; Or=9.0e-5; OL=1-Om-Or   # Or incl. 3.046 nu (massless approx)
E2=lambda a: Or/a**4+Om/a**3+OL
dlnH=lambda a: 0.5*(-4*Or/a**4-3*Om/a**3)/E2(a)
a_dec=1/1090.
# exact plate relation
Z=lambda D:1+D+D**6/729; Zp=lambda D:1+6*D**5/729; Zpp=lambda D:30*D**4/729
Lp=lambda D:Zp(D)/Z(D); Lpp=lambda D:Zpp(D)/Z(D)-(Zp(D)/Z(D))**2
D0=7.947499; mu=Lp(D0)
cs2_D=lambda D:(mu-Lp(D))/(D*(-Lpp(D)))
def make_cs2(s0,exact=True,const=None):
    if const is not None: return (lambda a: const), 0.
    if not exact: return (lambda a: s0*a**-3), (s0/1.0)**(1/3)
    Dt=D0*(1+s0)        # today's D (c_s^2 ~ dD/D0)
    K=mu-Lp(Dt)
    def D_of(a):
        tgt=K*a**-3
        if tgt>=mu-Lp(16.2): return 16.2
        return brentq(lambda D:(mu-Lp(D))-tgt, D0, 16.2)
    # formation: c_s^2=1 at D=16.2
    a_form=(K/(mu-Lp(16.211)))**(1/3)
    return (lambda a: cs2_D(D_of(a))), a_form
def T(k_h, s0=0., exact=True, const=None, a_end=1.0):
    k=k_h*h   # 1/Mpc
    a_ent=H0*np.sqrt(Or)/(c*k)
    cs2,a_form=make_cs2(s0,exact,const)
    a_s=max(a_ent,a_form*1.0001) if (const is None) else a_ent
    def rhs(N,y,press):
        a=np.exp(N); E=E2(a); g=1.5*(1/E)
        dc,dcp,db,dbp=y
        src=g*(Oc*dc+(Ob*db if a>a_dec else 0.))/a**3
        p=(cs2(a)*(c*k/(a*H0))**2/E) if press else 0.
        ddc=-(2+dlnH(a))*dcp+src-p*dc
        ddb=(-(2+dlnH(a))*dbp+src) if a>a_dec else 0.
        return [dcp,ddc,dbp,ddb]
    y0=[1+np.log(a_s/a_ent),1.,0.,0.]
    out=[]
    for press in (False,True):
        sol=solve_ivp(rhs,[np.log(a_s),np.log(a_end)],y0,args=(press,),method='LSODA',rtol=1e-7,atol=1e-10)
        dc,db=sol.y[0,-1],sol.y[2,-1]
        out.append((Oc*dc+Ob*db)/Om)
    return out[1]/out[0]
