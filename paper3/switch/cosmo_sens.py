"""TC-LRIT II, Section 9: the switch as a fixed Omega_Lambda, and z_T carried through the measured Omega_m.
The switch condition fixes D_H, hence y_H = pi(1 - Omega_L(z))/sqrt(Omega_L(z)), hence Omega_L(z_T).
z_T then follows from Omega_L(z) = Omega_L,sw for the assumed cosmology:
    method A (analytic): (1 + z_T)^3 = (Omega_L0/Omega_m0) (1 - Omega_L,sw)/Omega_L,sw
    method B (pipeline): D_H(z) from the P11 single-triangle response, root of D_H(z) = D_sw.
Time since the switch: method A quadrature, method B the closed-form flat-LCDM age.
Group walls at z_obs: r_w = v_f [t(z_obs) - t(z_T)] (checked against paper4/lens/wall_ratios_0.037.out).
Inputs as lnN.py."""
import math, numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'lnN.py')).read().split('print("1.')[0])
yinv=lambda y: brentq(lambda O: math.pi*(1-O)/math.sqrt(O)-y,0.05,0.9999)
def OLsw(target,fun=Bbd): D=brentq(lambda D: fun(D)-target,1.5,2.6); return yinv(Q1(D)*D),D
TARGET={'Milky Way':244.0,'group':248.18}          # quoted targets (Section 9): z_T = 0.031 and 0.037 for Planck
VF=825*1.0227e-3                                  # kpc per Myr -> kpc/Myr = 0.8437
print("1. The switch as a fixed Omega_Lambda (independent of Omega_m0 and H0)")
OL_mw,Dmw=OLsw(244.0); print(f"   Milky Way: D_sw = {Dmw:.4f}, Omega_L(z_T) = {OL_mw:.4f}")
print(f"     at the exact P10 target 244.27: {OLsw(244.27)[0]:.4f}")
print(f"     largest single term: {OLsw(244.0-3.61+3.39,Bmax)[0]:.4f}; extra-wall bound: {OLsw(244.0,lambda D: Bbd(D)-2)[0]:.4f}")
print(f"     ln N x10 / /10: {OLsw(244+math.log(10))[0]:.4f} / {OLsw(244-math.log(10))[0]:.4f}")
for lab,L in (('dwarf',242.23),('group',248.18),('cluster',251.17)): print(f"   {lab}: Omega_L(z_T) = {OLsw(L)[0]:.4f}")
OL_gr=OLsw(TARGET['group'])[0]
def zA(Om,OLs): return ((1-Om)/Om*(1-OLs)/OLs)**(1/3)-1
def zB(Om,Dsw):
    OL=1-Om; OLz=lambda z: OL/(Om*(1+z)**3+OL); yH=lambda z: np.pi*(1-OLz(z))/np.sqrt(OLz(z))
    return brentq(lambda z: brentq(lambda D: Q1(D)*D-yH(z),0.05,20)-Dsw,-0.5,0.5)
def tA(z,Om,H0=67.4): return quad(lambda x: 977.8/H0/((1+x)*np.sqrt(Om*(1+x)**3+1-Om)),z,np.inf)[0]
def tB(z,Om,H0=67.4): OL=1-Om; return 977.8/H0*2/(3*math.sqrt(OL))*math.asinh(math.sqrt(OL/Om)*(1+z)**-1.5)
print("2. H0 drops out of z_T: y_H = (1/2) Omega_m(z) c H(z) / a0 with a0 = c H0 sqrt(Omega_L0) / 2 pi")
for H0 in (67.4,73.0):
    Om=0.315; Hz=lambda z: H0*math.sqrt(Om*(1+z)**3+1-Om); a0=H0*math.sqrt(1-Om)/(2*math.pi)   # c = 1
    yH=lambda z: 0.5*Om*(1+z)**3*H0**2/Hz(z)**2*Hz(z)/a0
    print(f"   H0 = {H0}: z_T = {brentq(lambda z: brentq(lambda D: Q1(D)*D-yH(z),0.05,20)-Dmw,-0.5,0.5):.4f}; time since switch {tA(0,Om,H0)-tA(0.0312,Om,H0):.3f} Gyr")
print("3. z_T and time since the switch by assumed cosmology (Milky Way; groups)")
CASES=(('Planck 2018',0.315),('Planck -1 sigma',0.315-0.0073),('Planck +1 sigma',0.315+0.0073),
       ('DESI DR2 BAO',0.2975),('Pantheon+',0.334),('DES-SN5YR',0.352))
for lab,Om in CASES:
    za,zb=zA(Om,OL_mw),zB(Om,Dmw); zg=zA(Om,OL_gr)
    if za>0:
        ta,tb=tA(0,Om)-tA(za,Om),tB(0,Om)-tB(za,Om)
        rw=[VF*1e3*(tA(zo,Om)-tA(zg,Om)) if zg>zo else 0 for zo in (0.01,0.02,0.03)]
        print(f"   {lab:16s} Om={Om:.4f}: MW z_T {za:.4f} (pipeline {zb:.4f}), {ta:.3f} Gyr ago (closed form {tb:.3f}); "
              f"groups z_T {zg:.4f}, walls at z=0.01/0.02/0.03: {rw[0]:.0f}/{rw[1]:.0f}/{rw[2]:.0f} kpc")
    else:
        print(f"   {lab:16s} Om={Om:.4f}: MW z_T {za:.4f} (pipeline {zb:.4f}): no switch yet, in {tA(za,Om)-tA(0,Om):.2f} Gyr; groups z_T {zg:.4f}")
print(f"   check: group walls at z_T = 0.037 exactly (Planck): {VF*1e3*(tA(0.01,0.315)-tA(0.037,0.315)):.0f}/{VF*1e3*(tA(0.02,0.315)-tA(0.037,0.315)):.0f}/{VF*1e3*(tA(0.03,0.315)-tA(0.037,0.315)):.0f} kpc (wall_ratios_0.037.out: 319/200/82)")
print("4. Slopes at Planck: dz_T/dOm =",f"{(zA(0.3151,OL_mw)-zA(0.3149,OL_mw))/2e-4:.2f};",
      f"dz_T/dOmega_L,sw = {(zA(0.315,OL_mw+1e-4)-zA(0.315,OL_mw-1e-4))/2e-4:.2f}")
