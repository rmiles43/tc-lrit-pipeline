"""TC-LRIT II, Section 10 and Appendix C: ways to give faint dwarfs more effective mass under TC, each tested.
1. Later switch for low-mass systems (P10): switch epochs by baryonic mass.            -> all switched 0.15-0.21 Gyr ago
2. Non-equilibrium after conversion: central mass before/after, removal time vs t_dyn.  -> removal ~0.3 Myr, 4-7 t_dyn since
3. A background acceleration floor (from the cosmic field of P11): SPARC chi2.          -> excluded
4. Galactic-law variants in the deep regime (weights D, D/3, percolation; cap 0.8 or none) and a deep-MOND check.
5. Astrophysical systematics: M*/L and extra dispersion needed.
Run from .work/emerge (uses sat_surv.py, shared/sparc_data/hyb.py, paper3/switch/lnN.py)."""
import os, math, numpy as np
from scipy.optimize import brentq
R='/home/claude/work/pipeline' if not os.environ.get('TCLRIT_REPO') else os.environ['TCLRIT_REPO']
W=R+'/.work'; os.chdir(W+'/emerge')
exec(open(W+'/rev6/sat_surv.py').read().split('print("N =",len(rows))')[0])
os.chdir(R+'/shared/sparc_data'); exec(open('hyb.py').read().split("\nif __name__=='__main__':")[0]); os.chdir(W+'/emerge')
Lv=lambda MV: 10**(-0.4*(MV-4.83)); A=1.8e8
F=(('Phoenix',Lv(-9.89),0.274*np.sqrt(0.70),9.3,1.5e6+1.33*1.2e5),('Leo T',Lv(-8.3),0.167*np.sqrt(0.88),7.5,3.6e5+1.33*2.8e5),
   ('Tucana',Lv(-9.54),0.284*np.sqrt(0.52),6.2,1.1e6),('Eridanus II',Lv(-7.1),0.280*np.sqrt(0.52),6.9,1.2e5),('And XXVIII',Lv(-9.1),0.316*np.sqrt(0.58),6.6,7.4e5))
Gq={'__file__':R+'/paper3/switch/lnN.py'}; exec(open(R+'/paper3/switch/lnN.py').read().split('print("1.')[0],Gq)
print("1. Switch epoch by baryonic mass (P10)")
for n,L,Re,s,Mb in (('Milky Way',0,0,0,1e11),)+F:
    z=0.03
    for _ in range(20):
        T=Gq['raw'](Mb,Gq['age'](z))-6.60; D=brentq(lambda D: Gq['Bbd'](D)-T,1.3,2.6); zn=brentq(lambda zz: Gq['DH'](zz)-D,-0.6,0.5)
        if abs(zn-z)<1e-6: break
        z=zn
    print(f"   {n:12s} M_b={Mb:.1e}: z_T={z:.4f}, {Gq['age'](0)-Gq['age'](z):.3f} Gyr ago")
print("2. Mass inside r_1/2 before (closed halo, satellite fit A = 1.8e8) and after (TC alone); observed (Wolf)")
def sig(L,Re,gfun):
    Mst=2*L; x=np.logspace(-3,3,4000); r=x*Re; rho=(1+x**2)**-2.5; Mr=Mst*x**3/(1+x**2)**1.5
    gN=G*Mr*Ms/(r*kpc)**2; g=gfun(gN); P=ctz((rho*g)[::-1],-(r*kpc)[::-1],initial=0)[::-1]
    return np.sqrt(np.trapezoid(P*r**2,r)/np.trapezoid(rho*r**2,r))/1e3
for n,L,Re,s,Mb in F:
    Mst=2*L; Mp=1e10*(Mst/A)**(1/1.8); c=cDM(Mp); r12=4/3*Re; r=np.logspace(-3,2,8000)
    Mr=Mst*(r/Re)**3/(1+(r/Re)**2)**1.5; gN=G*Mr*Ms/(r*kpc)**2
    Mpre=np.interp(r12,r,Mr)+nfw_M(r12,Mp,c); Mpost=np.interp(r12,r,J.g_own(gN))*(r12*kpc)**2/(G*Ms); Mw=3*(s*1e3)**2*r12*kpc/(G*Ms)
    print(f"   {n:12s} before {Mpre:.1e}, after {Mpost:.1e} ({1-Mpost/Mpre:.0%} lost); observed {Mw:.1e}; removal {r12/0.8437:.2f} Myr, t_dyn {r12*3.0857e16/s/3.156e13:.0f} Myr")
print("3. Acceleration floor added to the adopted law: SPARC chi2+prior")
yy,gg=lawH('D',L=0.8)
for k in (0.0,0.02,0.05,0.1,0.2): print(f"   floor {k:.2f} a0: {fitall(yy,gg+k)[0]:.0f}")
print("   faint dwarfs need about 0.1-0.2 a0 at r_1/2:",", ".join(f"{n} {3*(s*1e3)**2/(4/3*Re*kpc)/J.a0:.2f}" for n,L,Re,s,Mb in F))
print("4. Law variants in the deep regime: faint median pred/obs")
for wk in ('D','D/3','perc'):
    for Lc in (0.8,10.0):
        y2,g2=lawH(wk,L=Lc); f=lambda gN: J.a0*np.interp(gN/J.a0,y2,g2)
        print(f"   w={wk:5s} cap {Lc:4.1f}: {np.median([sig(L,Re,f)/s for n,L,Re,s,Mb in F]):.2f}")
print(f"   deep-MOND check g = sqrt(gN a0) + gN: {np.median([sig(L,Re,lambda gN: np.sqrt(gN*J.a0)+gN)/s for n,L,Re,s,Mb in F]):.2f}")
print("5. Needed M*/L (deep regime, from 2) and extra dispersion in quadrature")
for n,L,Re,s,Mb in F:
    p=sig(L,Re,J.g_own)/s; print(f"   {n:12s} M*/L {2/p**4:5.1f}; extra {math.sqrt(s*s-(p*s)**2):.1f} km/s")
