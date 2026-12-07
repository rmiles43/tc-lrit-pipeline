import numpy as np
from scipy.optimize import brentq
G=6.674e-11; Ms=1.989e30; kpc=3.086e19; a0=0.90e-10
Z=lambda D:1+D+D**6/729; Q=lambda D:1-1/Z(D)
def Dof(gN): return brentq(lambda D:Q(D)*D-gN/a0,1e-12,1e6,xtol=1e-15,rtol=1e-12)
sats={ # L_V, Re(kpc), dist(kpc), sigma_obs, err, vc_MW at dist
 "Draco":(2.9e5,0.221,76,9.1,1.2,185),
 "Fornax":(2.0e7,0.710,147,11.7,0.9,175),
 "Crater II":(1.6e5,1.066,117,2.7,0.3,175)}
print("%-10s %4s %7s | %6s %7s %7s %7s | obs"%("sat","Ups","r12kpc","Newt","ownTC","iso-est","MW-EFE"))
for n,(L,Re,d,so,se,vc) in sats.items():
  for U in [1,2,3]:
    M=U*L*Ms; r=4/3*Re*kpc; gN=G*(M/2)/r**2
    sN=np.sqrt(gN*r/3)/1e3
    D=Dof(gN); s_own=np.sqrt(a0*D*r/3)/1e3
    s_iso=(4/81*G*M*a0)**0.25/1e3
    ge=(vc*1e3)**2/(d*kpc); De=ge/a0
    # EFE quasi-Newtonian: G_eff=G/Q(De) (only if internal< external)
    s_efe=np.sqrt(gN/Q(De)*r/3)/1e3
    print("%-10s %4.0f %7.3f | %6.2f %7.2f %7.2f %7.2f | %.1f±%.1f  (D_int=%.3f, D_ext=%.3f)"%(n,U,r/kpc,sN,s_own,s_iso,s_efe,so,se,gN/a0,De))
# timing: MW nucleates z=0.039, dwarfs 0.036
H0=67.4e3/3.0857e22; Gyr=3.156e16
def tl(z):
    from scipy.integrate import quad
    return quad(lambda x:1/((1+x)*np.sqrt(0.315*(1+x)**3+0.685)),0,z)[0]/H0/Gyr*1e3
dt=tl(0.039)-tl(0.036); print("gap MW->dwarf nucleation = %.1f Myr"%dt)
for n,(L,Re,d,*_ ) in sats.items():
  for v in [4200,1160]:
    t=d*kpc/1e3/v/3.156e13
    print(" %s wall arrival at v=%d: %.0f Myr -> %s"%(n,v,t,"own domain" if t>dt else "MW engulfs first"))
# MW phantom density at satellite & swept-in mass; local phantom mass inside r12
for n,(L,Re,d,so,se,vc) in sats.items():
  rho=(vc*1e3)**2/(4*np.pi*G*(d*kpc)**2); r=4/3*Re*kpc
  print(n,"MW rho_ph=%.2e kg/m3, mass within r12 = %.2e Msun"%(rho,rho*4/3*np.pi*r**3/Ms))
# kink sheath: frame deflection accel v^2/R
for n,R in [("Draco",0.5),("Crater II",2.0)]:
  v=2e5; print(n,"sheath accel v^2/R = %.2e m/s2 = %.1f a0"%(v**2/(R*kpc),v**2/(R*kpc)/a0))
print("\n--- refined ---")
for n,(L,Re,d,so,se,vc) in sats.items():
  ge=(vc*1e3)**2/(d*kpc); rho=(vc*1e3)**2/(4*np.pi*G*(d*kpc)**2)
  for U in [1,2,3]:
    M=U*L*Ms; r=4/3*Re*kpc; gN=G*(M/2)/r**2
    g_noframe = gN + 4/3*np.pi*G*rho*r
    s_nf=np.sqrt(g_noframe*r/3)/1e3
    gi=brentq(lambda g: g*Q(np.sqrt(g**2+ge**2)/a0)-gN,1e-18,1e-6,xtol=1e-22,rtol=1e-12)
    s_efe=np.sqrt(gi*r/3)/1e3
    D=Dof(gN); s_own=np.sqrt(a0*D*r/3)/1e3
    print("%-10s U=%d  no-own-frame %.2f | own frame (no EFE) %.2f | MOND+EFE %.2f | obs %.1f±%.1f"%(n,U,s_nf,s_own,s_efe,so,se))
