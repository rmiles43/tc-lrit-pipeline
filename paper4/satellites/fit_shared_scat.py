"""Referee point A3 (second round): an intrinsic-scatter term fitted and shared by TC and Lambda-CDM, with the shared
binary dispersion. For each (f, sigma_b) each model refits its normalisation; the shared values maximise the summed likelihood.
SCATINT=pred (adopted): fractional scatter f about the predicted dispersion; SCATINT=obs: fractional floor on the observed one.
Environment otherwise as fit_noise.py. Usage: SCATINT=pred EST=apgal APGAL=... ROT=1 ROTALL=1 python3 fit_shared_scat.py"""
import os, sys, numpy as np
from scipy.optimize import minimize_scalar, minimize
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ['BIN'] = 'fit'
s = open(os.path.join(HERE, 'fit_noise.py')).read(); s = s[:s.index('print(f"EST=')]
__file__ = os.path.join(HERE, 'fit_noise.py'); exec(s)
def best(mode, f, sb):
    FL[0] = f
    r = minimize_scalar(lambda la: tot(mode, la, 0.0, sb), bounds=(3.0, 10.0), method='bounded', options={'xatol': 1e-4})
    return r.fun, r.x
def joint(x):
    f, sb = abs(x[0]), abs(x[1])
    return best('surv', f, sb)[0] + best('LCDM', f, sb)[0]
FG = np.arange(0, 0.61, 0.05); SBG = np.arange(0, 3.01, 0.5)
grid = np.array([[joint([f, sb]) for sb in SBG] for f in FG]); i, j = np.unravel_index(np.argmin(grid), grid.shape)
r = minimize(joint, [FG[i] + 0.01, SBG[j] + 0.05], method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-4})
f, sb = abs(r.x[0]), abs(r.x[1])
T, L = best('surv', f, sb), best('LCDM', f, sb)
# second optimiser on the normalisations at the shared values
FL[0] = f
chk = {m: minimize(lambda x: tot(m, x[0], 0.0, sb), [best(m, f, sb)[1] + 0.3], method='Nelder-Mead', options={'xatol': 1e-5, 'fatol': 1e-5}).fun for m in ('surv', 'LCDM')}
sep = {m: minimize(lambda x: best(m, abs(x[0]), abs(x[1]))[0], [f, sb + 0.05], method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-4}) for m in ('surv', 'LCDM')}
FL[0] = f; eT = m2lnL_each('surv', T[1], 0.0, sb); eL = m2lnL_each('LCDM', L[1], 0.0, sb); n = KEEP.sum()
print(f"SCATINT={SCATINT} EST={EST} CORE={os.environ.get('CORE','none')} ROT={ROT} ROTK={ROTK:.3f} EXCL={EXCL}: n = {n}")
print(f"separately: TC f {abs(sep['surv'].x[0]):.3f}, sigma_b {abs(sep['surv'].x[1]):.2f} -> {sep['surv'].fun:.2f}; LCDM f {abs(sep['LCDM'].x[0]):.3f}, sigma_b {abs(sep['LCDM'].x[1]):.2f} -> {sep['LCDM'].fun:.2f}; LCDM - TC = {sep['LCDM'].fun - sep['surv'].fun:+.2f}")
print(f"shared f = {f:.3f}, sigma_b = {sb:.3f} km/s: TC {T[0]:.2f} (log A {T[1]:.3f}; Nelder-Mead {chk['surv']:.2f}), LCDM {L[0]:.2f} (log A {L[1]:.3f}; Nelder-Mead {chk['LCDM']:.2f}); LCDM - TC = {L[0]-T[0]:+.2f}")
print(f"   satellites TC {eT[:NS][KEEP[:NS]].sum():.1f} / LCDM {eL[:NS][KEEP[:NS]].sum():.1f}; isolated {eT[NS:][KEEP[NS:]].sum():.1f} / {eL[NS:][KEEP[NS:]].sum():.1f}")
print(f"   shared f and sigma_b serve both; one parameter each: dAIC = dBIC = {L[0]-T[0]:+.2f}; with P12: dAIC {L[0]-T[0]-2:+.2f}, dBIC {L[0]-T[0]-np.log(n):+.2f} (positive favours TC)")
print("   LCDM - TC at fixed f (sigma_b refitted): " + ", ".join(f"{fv:.2f}: {grid[k].min() and (min(best('LCDM', fv, sv)[0] - best('surv', fv, sv)[0] for sv in [SBG[np.argmin(grid[k])]])):+.1f}" for k, fv in enumerate(FG) if k % 2 == 0))
