"""TC-LRIT II, Sections 7 and 9: the switch window restated in Omega_Lambda and in time since the switch, and the effect
of H0 on the walls. The window z_T < 0.135 was set with Planck 2018 from the Milky Way's outer mass, which depends on the
time since the switch. Method A: quadrature of the flat-LCDM age; method B: closed-form age.
Group walls: r_w = v_f [t(z_obs) - t(z_T)] during free advance (checked against paper4/lens/wall_ratios_0.037.out).
Milky Way walls at H0 = 73 come from paper4/mw/zt_h0.py (same wall model, time since the switch changed)."""
import math, numpy as np
from scipy.integrate import quad
Om,OL=0.315,0.685; VF=825*1.0227e-3   # kpc per Myr
OLz=lambda z: OL/(Om*(1+z)**3+OL)
tA=lambda z,H0: quad(lambda x: 977.8/H0/((1+x)*np.sqrt(Om*(1+x)**3+OL)),z,np.inf)[0]
tB=lambda z,H0: 977.8/H0*2/(3*math.sqrt(OL))*math.asinh(math.sqrt(OL/Om)*(1+z)**-1.5)
zw=0.135
print("1. The window z_T < 0.135 (Planck 2018, Delta chi2 = 4 on the Milky Way outer mass)")
HL=67.4*math.sqrt(OL); Hz=67.4*math.sqrt(Om*(1+zw)**3+OL)
print(f"   Omega_L(z_T) > {OLz(zw):.4f}  (from H_Lambda^2/H(z)^2: {HL**2/Hz**2:.4f})")
for H0 in (67.4,73.0):
    print(f"   H0 = {H0}: time since the switch < {tA(0,H0)-tA(zw,H0):.3f} Gyr (closed form {tB(0,H0)-tB(zw,H0):.3f})")
print("   Window in time since the switch, other datasets (H0 = 67.4): z_T limit for the same time since the switch")
T=tA(0,67.4)-tA(zw,67.4)
for lab,om in (('DESI DR2 BAO',0.2975),('Pantheon+',0.334)):
    t0=lambda z: quad(lambda x: 977.8/67.4/((1+x)*np.sqrt(om*(1+x)**3+1-om)),z,np.inf)[0]
    from scipy.optimize import brentq
    zl=brentq(lambda z: t0(0)-t0(z)-T,0.01,1); O=(1-om)/(om*(1+zl)**3+1-om)
    print(f"   {lab}: z_T < {zl:.4f}, Omega_L(z_T) > {O:.4f}")
print("2. H0 and the time since the switch (Planck Omega_m; z_T fixed by Omega_L = 0.665, independent of H0)")
for lab,zT in (('Milky Way',0.0312),('groups',0.037)):
    for H0 in (67.4,73.0):
        print(f"   {lab:9s} H0 = {H0}: {tA(0,H0)-tA(zT,H0):.3f} Gyr (closed form {tB(0,H0)-tB(zT,H0):.3f})")
print("3. Gas-poor group walls at z = 0.01 / 0.02 / 0.03 (group switch z_T = 0.037)")
for H0 in (67.4,73.0):
    rA=[VF*1e3*(tA(z,H0)-tA(0.037,H0)) for z in (0.01,0.02,0.03)]; rB=[VF*1e3*(tB(z,H0)-tB(0.037,H0)) for z in (0.01,0.02,0.03)]
    print(f"   H0 = {H0}: {rA[0]:.0f} / {rA[1]:.0f} / {rA[2]:.0f} kpc (closed form {rB[0]:.0f} / {rB[1]:.0f} / {rB[2]:.0f})")
