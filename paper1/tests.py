import numpy as np
from scipy.optimize import brentq, minimize_scalar
e=np.e
print("=== 1. Plate w, c_s^2 against Planck-likelihood GDM bounds ===")
for lab,w0 in [("BAO+distance-prior bound",1.3e-13),("small-scale bound (dD/D0=1.3e-22)",6.5e-23),("formation model (dD/D0=4.46e-48, Appendix A)",2.23e-48)]:
    row=[]
    for a in [1e-4,3e-4,1/1090.,1/3.2,1.0]:
        w=w0*a**-3; row.append(f"{w:.1e}/{2*w:.1e}")
    print(lab,"  w/c_s2 at a=1e-4, a_eq, a_rec, z=2.2, today:",row)
# fraction of total density in the plate's stiff phase (w>0.01): from formation
# dD/D0 ~ a^-3 relative; stiff phase lasts ~1 e-fold; rho_plate/rho_rad at formation 3e-12
print("plate/radiation at formation 2.1e-12 (formation_form.py; up to 4.7e-12 with the s-decay dilution) -> any w<=1 there shifts N_eff by <1e-11")
# Delta chi2 bound: fractional C_l change <= eps; Delta chi2 <= eps^2 * (total S/N)^2
for SN in [1e3,3e3]:
    print("total S/N",SN,"eps 7e-10 -> Delta chi2 <=",(7e-10*SN)**2)

print("\n=== 2. Coexistence with empty plate fixes mu ===")
# closed lattice: lnZ=6 ln(D/3); P=-M^4[lnZ-mu D]; stationary (attractor) D*=6/mu
def P_att(mu): Ds=6/mu; return -(6*np.log(Ds/3)-mu*Ds)   # in M^4
for mu in [0.70,0.72,2/e,0.75]:
    print(f"mu={mu:.4f}  D*={6/mu:.4f}  P(D*)={P_att(mu):+.4f} M^4  closed form 6[1-ln(2/mu)]={6*(1-np.log(2/mu)):+.4f}")
# saturation point of a droplet: P(D_s)=0 with P_D>0 (D>6/mu): 6 ln(D/3)=mu D, larger root
def Ds(mu):
    f=lambda D:6*np.log(D/3)-mu*D
    if mu>2/e: return None
    if abs(mu-2/e)<1e-12: return 3*e
    return brentq(f,6/mu,200)
for mu in [0.60,0.70,0.72,0.73,2/e]:
    d=Ds(mu); cs2=mu*d/6-1
    print(f"mu={mu:.4f}: droplet saturation D_s={d:.4f}, energy/charge D_s (units M), interior c_s^2={cs2:.3e}; homogeneous vac energy {-P_att(mu):.3e} M^4")
print("mu>2/e: no root -> no self-bound droplet; homogeneous plate has P>0 (negative vacuum energy)")
# energy per charge comparison at charge density n (units M^3): homogeneous ~ D* + vac/n ; separated D_s
mu=0.72; d=Ds(mu); vac=-P_att(mu)
for n in [1e-1,1e-3,1e-6]:
    print(f"mu=0.72 n={n:g}: homogeneous {6/mu+vac/n:.3f}  fragmented {d:.3f}")

print("\n=== 3. Incoherent admixture: does a dust point survive? ===")
# rate map: coherent x_eff = x ; incoherent (classical hard-core Poisson) x_eff = e^x - 1
def g(D,f):
    x=D/3; xe=(1-f)*x+f*(np.exp(x)-1); return 6*np.log(xe)/D   # lnZ/D on closed lattice
def has_max(f):
    Dg=np.linspace(3.1,400,40000); v=g(Dg,f); i=np.argmax(v)
    return i<len(Dg)-50, Dg[i], v[i]
lo,hi=0.0,1.0
for _ in range(50):
    m=(lo+hi)/2
    ok,_,_=has_max(m)
    lo,hi=(m,hi) if ok else (lo,m)
print("critical incoherent fraction f_c =",round(lo,4))
for f in [0,1e-6,1e-3,0.005,0.01,0.015]:
    ok,D0,mu=has_max(f)
    if ok: print(f"f={f:g}: dust point D0={D0:.4f}, mu={mu:.5f}, droplet mass shift D0/3e-1={D0/(3*e)-1:+.2e} (absorbed by M)")
print("phase-slip fraction per tick e^(-2*17.69) =",np.exp(-2*17.69))
