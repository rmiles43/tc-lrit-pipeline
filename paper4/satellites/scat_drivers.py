"""Which galaxies carry the comparison once the shared intrinsic scatter is fitted (fit_shared_scat_apgal_pred.out):
per-galaxy -2 ln L of each model at its optimum, the largest differences, and leave-one-out refits of the shared fit
for the five largest. Usage: python3 scat_drivers.py"""
import os, re, contextlib, io, numpy as np
from scipy.optimize import minimize_scalar, minimize
HERE = os.path.dirname(os.path.abspath(__file__))
AP = ''
AP = AP or ("Fornax:1000000;Leo I:1000000;NGC 147:1000000;NGC 185:1000000;Draco:1000000;VV 124:1000000;Andromeda II:2.34;"
            "IC 1613:1.09;NGC 6822:1.44;Cassiopeia III:1.30;Andromeda VII:1.59;Andromeda XXI:1.59;Andromeda XXV:2.01")
os.environ.update(EST='apgal', APGAL=AP, ROT='1', ROTALL='1', BIN='fit', CUT='pace', SCAT='elves', MMIN='8.0', SCATINT='pred')
s = open(os.path.join(HERE, 'fit_noise.py')).read(); s = s[:s.index('print(f"EST=')]
__file__ = os.path.join(HERE, 'fit_noise.py')
with contextlib.redirect_stdout(io.StringIO()): exec(s)
t = open(os.path.join(HERE, 'fit_shared_scat_apgal_pred.out')).read()
m = re.search(r"shared f = ([\d.]+), sigma_b = ([\d.]+) km/s: TC [\d.]+ \(log A ([\d.]+);.*LCDM [\d.]+ \(log A ([\d.]+);", t)
f0, sb0, lT, lL = map(float, m.groups()); FL[0] = f0
eT = m2lnL_each('surv', lT, 0.0, sb0); eL = m2lnL_each('LCDM', lL, 0.0, sb0); d = eL - eT
names = [g[0] for g in GAL]; idx = [i for i in np.argsort(-np.abs(d)) if KEEP[i]]
print(f"shared f {f0:.3f}, sigma_b {sb0:.3f}: LCDM - TC = {d[KEEP].sum():+.2f}; satellites {d[:NS][KEEP[:NS]].sum():+.2f}, isolated {d[NS:][KEEP[NS:]].sum():+.2f}")
print("largest per-galaxy differences (positive favours TC): " + ", ".join(f"{names[i]} {d[i]:+.1f}" for i in idx[:10]))
pos = np.sort(d[KEEP])[::-1]; print(f"galaxies favouring TC: {np.sum(d[KEEP] > 0)} of {KEEP.sum()}; top five sum {pos[:5].sum():+.1f}; without the top five the rest sum {pos[5:].sum():+.1f}")
def joint(x):
    f, sb = abs(x[0]), abs(x[1]); FL[0] = f
    return sum(minimize_scalar(lambda la: tot(mo, la, 0.0, sb), bounds=(3, 10), method='bounded', options={'xatol': 1e-4}).fun for mo in ('surv', 'LCDM'))
def delta(x):
    f, sb = abs(x[0]), abs(x[1]); FL[0] = f
    T = minimize_scalar(lambda la: tot('surv', la, 0.0, sb), bounds=(3, 10), method='bounded', options={'xatol': 1e-4}).fun
    L = minimize_scalar(lambda la: tot('LCDM', la, 0.0, sb), bounds=(3, 10), method='bounded', options={'xatol': 1e-4}).fun
    return L - T
for i in [k for k in idx if d[k] > 0][:5]:
    KEEP[i] = False
    r = minimize(joint, [f0, sb0], method='Nelder-Mead', options={'xatol': 1e-3, 'fatol': 1e-3})
    print(f"   without {names[i]}: shared f {abs(r.x[0]):.3f}, sigma_b {abs(r.x[1]):.2f}, LCDM - TC = {delta(r.x):+.2f}", flush=True)
    KEEP[i] = True
