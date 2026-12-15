"""TC-LRIT II Section 10 and Appendix C, referee point A2: one binary dispersion sigma_b shared by TC and Lambda-CDM.
For each sigma_b on a grid (0-3 km/s, step 0.05) each model refits its normalisation; the shared value maximises the summed
likelihood of the two models (binaries are a property of the stars, so one value serves both); the comparison is quoted there and
across 0-2 km/s. Two optimisers for the normalisation (bounded scalar search; grid + Nelder-Mead). Environment as fit_noise.py
(EST, CUT, SCAT, MMIN, ROT, ROTK, ROTALL, EXCL); BIN is forced on. Usage: ROT=1 ROTALL=1 python3 fit_shared.py"""
import os, sys, numpy as np
from scipy.optimize import minimize_scalar, minimize
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['BIN'] = 'fit'
s = open(os.path.join(HERE, 'fit_noise.py')).read(); s = s[:s.index('print(f"EST=')]
__file__ = os.path.join(HERE, 'fit_noise.py'); exec(s)
def best(mode, sb):
    r = minimize_scalar(lambda la: tot(mode, la, 0.0, sb), bounds=(3.0, 10.0), method='bounded', options={'xatol': 1e-4})
    return r.fun, r.x
SBG = np.round(np.arange(0, 3.001, 0.05), 3)
prof = {m: np.array([best(m, sb) for sb in SBG]) for m in ('surv', 'LCDM')}
tot2 = prof['surv'][:, 0] + prof['LCDM'][:, 0]; k = int(np.argmin(tot2)); sbs = SBG[k]
# refine the shared value and check the normalisations with a second optimiser
r = minimize_scalar(lambda sb: best('surv', sb)[0] + best('LCDM', sb)[0], bounds=(max(0, sbs-0.1), sbs+0.1), method='bounded')
sbs = r.x
chk = {m: minimize(lambda x: tot(m, x[0], 0.0, sbs), [best(m, sbs)[1] + 0.3], method='Nelder-Mead', options={'xatol': 1e-5, 'fatol': 1e-5}).fun for m in ('surv', 'LCDM')}
T, L = best('surv', sbs), best('LCDM', sbs)
n = KEEP.sum()
print(f"EST={EST} CUT={CUT} SCAT={SCAT} ROT={ROT} ROTK={ROTK:.3f} ROTALL={ROTALL} EXCL={EXCL}: n = {n}")
print(f"separately: TC sigma_b {SBG[np.argmin(prof['surv'][:,0])]:.2f} -> {prof['surv'][:,0].min():.2f}; LCDM sigma_b {SBG[np.argmin(prof['LCDM'][:,0])]:.2f} -> {prof['LCDM'][:,0].min():.2f}; LCDM - TC = {prof['LCDM'][:,0].min()-prof['surv'][:,0].min():+.2f}")
print(f"shared sigma_b = {sbs:.3f} km/s: TC {T[0]:.2f} (log A {T[1]:.3f}; Nelder-Mead {chk['surv']:.2f}), LCDM {L[0]:.2f} (log A {L[1]:.3f}; Nelder-Mead {chk['LCDM']:.2f}); LCDM - TC = {L[0]-T[0]:+.2f}")
print(f"   shared sigma_b is one parameter for both; each model has 1 of its own: dAIC = dBIC = {L[0]-T[0]:+.2f}; with P12: dAIC {L[0]-T[0]-2:+.2f}, dBIC {L[0]-T[0]-np.log(n):+.2f} (positive favours TC)")
print("   LCDM - TC at fixed sigma_b: " + ", ".join(f"{sb:.1f}: {prof['LCDM'][i,0]-prof['surv'][i,0]:+.1f}" for i, sb in enumerate(SBG) if round(sb*10) % 5 == 0 and sb <= 2.0))
