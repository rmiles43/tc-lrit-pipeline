"""Feedback cores for the Lambda-CDM baseline (referee point: no feedback cores for bright irregulars).

core_factor(r, Mp, c, Mst, Re, name) multiplies the NFW enclosed mass of the pipeline (same normalisation and truncation),
so only the inner shape changes:
  CORE=dc14 : Di Cintio et al. 2014 (MNRAS 441, 2986) (alpha, beta, gamma) profile set by X = log10(M*/M_halo),
              valid for -4.1 < X < -1.3 (NFW below -4.1; X clipped at -1.3), with their concentration shift
              c_DC14 = c (1 + 0.00003 exp(3.4 (X + 4.5))); applied to every dwarf.
  CORE=cnfw : coreNFW of Read, Agertz & Collins 2016 (MNRAS 459, 2573): M(<r) = M_NFW(<r) tanh(r/r_c)^n,
              r_c = 1.75 R_e, n = tanh(kappa t_SF / t_dyn), kappa = 0.04, t_dyn = 2 pi sqrt(r_s^3 / G M_NFW(r_s)),
              t_SF = 14 Gyr for the isolated dwarfs that are gas-rich and still forming stars (listed in SF), and no core
              (n = 0) for quenched dwarfs, which Read et al. (2019) find cuspy.
CORETC=1 applies the same cores to TC's surviving closed-phase dark matter as well (sensitivity)."""
import os, numpy as np
CORE = os.environ.get('CORE', 'none'); CORETC = int(os.environ.get('CORETC', '0'))
SF = {'NGC 6822', 'IC 1613', 'VV 124', 'Pegasus dIrr', 'Leo A', 'Aquarius', 'Leo T', 'Phoenix'}
RHO_C = 277.5*0.674**2; GKPC = 4.30091e-6          # Msun/kpc^3; kpc (km/s)^2 / Msun
def _m(x): return np.log(1 + x) - x/(1 + x)
def dc14_abg(X):
    X = min(X, -1.3)
    a = 2.94 - np.log10((10**(X + 2.33))**-1.08 + (10**(X + 2.33))**2.29)
    b = 4.23 + 1.34*X + 0.26*X**2
    g = -0.06 + np.log10((10**(X + 2.56))**-0.68 + 10**(X + 2.56))
    return a, b, g
def core_factor(r, Mp, c, Mst, Re, name, mode):
    if CORE == 'none' or (mode != 'LCDM' and not CORETC): return np.ones_like(r)
    r200 = (3*Mp/(4*np.pi*200*RHO_C))**(1/3); rs = r200/c; rr = np.minimum(r, r200)
    nfw = _m(rr/rs)/_m(c)
    if CORE == 'cnfw':
        if name not in SF: return np.ones_like(r)
        tdyn = 2*np.pi*np.sqrt(rs**3/(GKPC*Mp*_m(1.0)/_m(c)))*0.9778          # Gyr (kpc/(km/s) = 0.9778 Gyr)
        n = np.tanh(0.04*14.0/tdyn)
        return np.tanh(r/(1.75*Re))**n
    X = np.log10(Mst/Mp)
    if X < -4.1: return np.ones_like(r)
    a, b, g = dc14_abg(X); cc = c*(1 + 0.00003*np.exp(3.4*(X + 4.5)))
    rm2 = r200/cc; rsd = rm2/((2 - g)/(b - 2))**(1/a)
    x = np.logspace(-6, np.log10(r200/rsd), 3000)
    rho = x**-g*(1 + x**a)**(-(b - g)/a); I = np.concatenate([[0], np.cumsum(0.5*(rho[1:]*x[1:]**3 + rho[:-1]*x[:-1]**3)*np.diff(np.log(x)))])
    I += rho[0]*x[0]**3/(3 - g)
    M = np.interp(np.log(np.maximum(rr/rsd, x[0])), np.log(x), I)/I[-1]
    return M/np.maximum(nfw, 1e-300)
