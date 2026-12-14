"""Referee point B2 (third round): can eRASS1 measure the hot gas of every group in the lensing sample?
Groups of M200c = 10^12.85-10^13.75 at 0.01 < z < 0.037; a gas-poor group is taken at the classification threshold,
X-ray luminosity a quarter of the typical relation (hot-gas mass half the typical, L ~ M_gas^2).
Method A: L_X from the Lovisari et al. (2015) bias-corrected group relation, log(L/1e43) = 1.66 log(M500/5e13) - 0.03
  (0.1-2.4 keV, h70), times 0.85 for the 0.2-2.3 keV band and 0.75 for the flux inside r500 (beta model, r_c = 0.1 r200).
Method B: L_X computed directly: beta model (beta 2/3, r_c = 0.1 r200), gas mass inside r500 = f_gas M500 with the typical
  group f_gas,500 = 0.08 (M500/5e13)^0.2 (Sun et al. 2009; Lovisari et al. 2015 range 0.05-0.10), emissivity
  n_e n_H Lambda, Lambda(0.2-2.3 keV; kT ~ 1 keV, 0.3 solar) = 1.0e-23 erg cm^3/s.
Counts: eRASS1 exposure 200 s (ecliptic equator; deeper elsewhere), ECF 1.07e12 cm^2/erg, background 3.7e-3 cts/s/arcmin^2
(Predehl et al. 2021), aperture r500. S/N = S / sqrt(S + B); the hot-gas mass error is half the luminosity error.
Usage: python3 erass_feasibility.py"""
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
H0 = 67.7; Om = 0.31; c = 299792.458; G = 4.30091e-9  # Mpc km^2/s^2/Msun
Mpc_cm = 3.0857e24; mp = 1.6726e-24; Msun = 1.989e33
def E(z): return np.sqrt(Om*(1+z)**3 + 1 - Om)
def Dc(z): return quad(lambda x: c/H0/E(x), 0, z)[0]
def rhoc(z): return 3*(H0*E(z))**2/(8*np.pi*G)          # Msun/Mpc^3
def mnfw(x): return np.log(1+x) - x/(1+x)
def r_delta(M200, z, D, cc=5.0):
    r200 = (3*M200/(4*np.pi*200*rhoc(z)))**(1/3); rs = r200/cc
    f = lambda r: M200*mnfw(r/rs)/mnfw(cc)/(4/3*np.pi*r**3) - D*rhoc(z)
    r = brentq(f, 0.05*r200, r200); return r, M200*mnfw(r/rs)/mnfw(cc), r200
def beta_frac(rap, rc, rout):  # fraction of emission (n^2) within projected rap for beta=2/3, truncated at rout (3D)
    em = lambda r: r**2/(1+(r/rc)**2)**2
    tot = quad(em, 0, rout)[0]
    # projected: emission at 3D radius r inside cylinder of radius rap
    inside = quad(lambda r: em(r)*(1.0 if r <= rap else 1 - np.sqrt(1 - (rap/r)**2)), 0, rout, limit=200)[0]
    return inside/tot
T_EXP, ECF, BKG = 200.0, 1.07e12, 3.7e-3
def LA(M500): return 1e43*10**(1.66*np.log10(M500/5e13*0.677/0.7) - 0.03)*(0.7/0.677)**2*0.85
def LB(M500, r500, r200, z):
    fg = 0.08*(M500/5e13)**0.2; Mg = fg*M500; rc = 0.1*r200
    shape = lambda r: 1/(1+(r/rc)**2)                   # rho_gas / rho0 (beta 2/3)
    I1 = quad(lambda r: 4*np.pi*r**2*shape(r), 0, r500)[0]; rho0 = Mg/I1        # Msun/Mpc^3
    I2 = quad(lambda r: 4*np.pi*r**2*shape(r)**2, 0, r500)[0]
    rho0_cgs = rho0*Msun/Mpc_cm**3; ne0 = rho0_cgs/(1.17*mp); nH0 = rho0_cgs/(1.41*mp)
    return ne0*nH0*1.0e-23*I2*Mpc_cm**3
print("z      M200c   r500/arcmin  L_typ A / B (1e42)  gas-poor counts S  bkg B  S/N   err on hot-gas mass")
rows = []
for z in (0.01, 0.02, 0.03, 0.037):
    DL = Dc(z)*(1+z); DA = Dc(z)/(1+z); arcmin = DA*np.pi/180/60
    for lM in (12.85, 13.3, 13.75):
        r500, M500, r200 = r_delta(10**lM, z, 500)
        fap = beta_frac(r500, 0.1*r200, r200)
        La, Lb = LA(M500)*fap, LB(M500, r500, r200, z)
        for lab, L in (('A', La), ('B', Lb)):
            S = 0.25*L/(4*np.pi*(DL*Mpc_cm)**2)*ECF*T_EXP; B = BKG*T_EXP*np.pi*(r500/arcmin)**2; sn = S/np.sqrt(S + B)
            rows.append((z, lM, lab, sn))
            if lab == 'A': line = f"{z:5.3f}  {lM:5.2f}  {r500/arcmin:6.1f}   {La/1e42:6.2f} / {Lb/1e42:6.2f}   "
            line += f"[{lab}] S {S:6.0f} B {B:5.0f} S/N {sn:5.1f} ({50/sn:4.0f}%)  "
        print(line)
# volume- and mass-function-weighted fraction of the sample above S/N 5 (hot-gas mass to 10%), 3 (17%)
import math
print()
for lab in 'AB':
    w_tot = 0; w5 = 0; w3 = 0
    for z in np.linspace(0.0105, 0.0365, 14):
        DL = Dc(z)*(1+z); DA = Dc(z)/(1+z); arcmin = DA*np.pi/180/60; dV = Dc(z)**2/E(z)
        for lM in np.linspace(12.87, 13.73, 12):
            w = dV*10**(-0.9*(lM - 12.85))                 # dn/dlnM ~ M^-0.9 over this range
            r500, M500, r200 = r_delta(10**lM, z, 500); fap = beta_frac(r500, 0.1*r200, r200)
            L = LA(M500)*fap if lab == 'A' else LB(M500, r500, r200, z)
            S = 0.25*L/(4*np.pi*(DL*Mpc_cm)**2)*ECF*T_EXP; B = BKG*T_EXP*np.pi*(r500/arcmin)**2; sn = S/np.sqrt(S + B)
            w_tot += w; w5 += w*(sn >= 5); w3 += w*(sn >= 3)
    print(f"method {lab}: fraction of the sample (by number) with the gas-poor threshold measured at S/N >= 5: {w5/w_tot:.2f}; >= 3: {w3/w_tot:.2f}")
print("\nwithin r2500 (the classification radius), and with four times the exposure (eRASS:4 depth):")
for ap in (2500,):
    for lab in 'AB':
        for texp in (200.0, 800.0):
            w_tot = w5 = w3 = 0
            for z in np.linspace(0.0105, 0.0365, 14):
                DL = Dc(z)*(1+z); DA = Dc(z)/(1+z); arcmin = DA*np.pi/180/60; dV = Dc(z)**2/E(z)
                for lM in np.linspace(12.87, 13.73, 12):
                    w = dV*10**(-0.9*(lM - 12.85))
                    r500, M500, r200 = r_delta(10**lM, z, 500); rap = r_delta(10**lM, z, ap)[0]
                    fap = beta_frac(rap, 0.1*r200, r200)
                    L = LA(M500)*fap if lab == 'A' else LB(M500, r500, r200, z)*fap/beta_frac(r500, 0.1*r200, r200)
                    S = 0.25*L/(4*np.pi*(DL*Mpc_cm)**2)*ECF*texp; B = BKG*texp*np.pi*(rap/arcmin)**2; sn = S/np.sqrt(S + B)
                    w_tot += w; w5 += w*(sn >= 5); w3 += w*(sn >= 3)
            print(f"  r{ap}, method {lab}, exposure {texp:.0f} s: fraction at S/N >= 5 {w5/w_tot:.2f}, >= 3 {w3/w_tot:.2f}")
