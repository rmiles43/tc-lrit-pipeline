"""Referee point A2 (third round): the intrinsic scatter f judged against outside estimates.
(1) Delta(-2 ln L) = LCDM - TC as a function of fixed f, with each model's normalisation and the shared sigma_b refitted;
(2) each model's likelihood marginalised over f under priors taken from simulations, two ways:
    method P: profile over log A and sigma_b at each f, integrate over f;
    method M: integrate over log A (flat, +-1 dex about the best) and sigma_b (flat, 0-3 km/s) as well.
Usage: python3 scat_prior.py"""
import os, contextlib, io, numpy as np
from scipy.optimize import minimize_scalar, minimize
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__))
AP = ("Fornax:1000000;Leo I:1000000;NGC 147:1000000;NGC 185:1000000;Draco:1000000;VV 124:1000000;Andromeda II:2.34;"
      "IC 1613:1.09;NGC 6822:1.44;Cassiopeia III:1.30;Andromeda VII:1.59;Andromeda XXI:1.59;Andromeda XXV:2.01")
os.environ.update(EST='apgal', APGAL=AP, ROT='1', ROTALL='1', BIN='fit', CUT='pace', SCAT='elves', MMIN='8.0', SCATINT='pred')
os.environ.update({k: v for k, v in [('EXCL', os.environ.get('EXCL', ''))] if v})
s = open(os.path.join(HERE, 'fit_noise.py')).read(); s = s[:s.index('print(f"EST=')]
__file__ = os.path.join(HERE, 'fit_noise.py')
with contextlib.redirect_stdout(io.StringIO()): exec(s)
def prof(mode, f, sb):
    FL[0] = f
    r = minimize_scalar(lambda la: tot(mode, la, 0.0, sb), bounds=(3.0, 10.0), method='bounded', options={'xatol': 1e-4}); return r.fun, r.x
def prof2(mode, f):
    r = minimize_scalar(lambda sb: prof(mode, f, sb)[0], bounds=(0.0, 3.0), method='bounded', options={'xatol': 1e-3}); return r.fun, r.x
FG = np.round(np.arange(0.0, 0.401, 0.02), 3)
# (1) fixed f, shared sigma_b refitted
rows = []
for f in FG:
    r = minimize_scalar(lambda sb: prof('surv', f, sb)[0] + prof('LCDM', f, sb)[0], bounds=(0.0, 3.0), method='bounded', options={'xatol': 1e-3})
    sb = r.x; T = prof('surv', f, sb)[0]; L = prof('LCDM', f, sb)[0]; rows.append((f, sb, T, L))
print("fixed f, shared sigma_b refitted:   f   sigma_b    TC      LCDM    LCDM-TC")
for f, sb, T, L in rows: print(f"  {f:5.2f}  {sb:5.2f}  {T:8.2f}  {L:8.2f}  {L-T:+6.2f}")
# (2) priors on f (scatter of sigma at fixed true mass; sigma ~ sqrt(M), so f ~ half the mass scatter)
PRI = {'APOSTLE, Wolf estimator (Campbell et al. 2017): 23% in mass -> f 0.115': (0.115, 0.35),
       'FIRE (Gonzalez-Samaniego et al. 2017): 68% range +19/-12% in mass -> f 0.08': (0.078, 0.35),
       'broad: log-uniform 0.05-0.30': None}
FF = np.round(np.arange(0.01, 0.4001, 0.01), 3)
PT = np.array([prof2('surv', f)[0] for f in FF]); PL = np.array([prof2('LCDM', f)[0] for f in FF])
def logprior(key):
    p = PRI[key]
    if p is None: w = np.where((FF >= 0.05) & (FF <= 0.30), 1.0 / FF, 0.0)
    else: med, sl = p; w = np.exp(-0.5 * (np.log(FF / med) / sl) ** 2) / FF
    w = w / w.sum(); return np.log(np.where(w > 0, w, 1e-300))
print("\nmethod P (profile over log A and sigma_b, integrate over f): ln B (TC vs LCDM), and Delta(-2 ln L)-equivalent = 2 ln B")
resP = {}
for k in PRI:
    lp = logprior(k); zT = logsumexp(lp - PT / 2); zL = logsumexp(lp - PL / 2); resP[k] = zT - zL
    fT = np.exp(logsumexp(lp - PT / 2, b=FF) - zT); fL = np.exp(logsumexp(lp - PL / 2, b=FF) - zL)
    print(f"  {k}: ln B = {zT-zL:+.2f} (2 ln B = {2*(zT-zL):+.2f}); posterior mean f: TC {fT:.3f}, LCDM {fL:.3f}")
# method M: full grid in (f, sigma_b, log A)
SBG = np.arange(0.0, 3.001, 0.25)
def lnZ_grid(mode):
    out = np.full((len(FF), len(SBG)), -np.inf)
    for i, f in enumerate(FF[::2]):
        pass
    return out
def lnL_cube(mode):
    best = {}
    cube = []
    for f in FF[::2]:
        row = []
        for sb in SBG:
            m0, la0 = prof(mode, f, sb)
            LA = la0 + np.linspace(-0.25, 0.25, 21)   # likelihood is negligible beyond this; prior width 2 dex
            v = np.array([tot(mode, la, 0.0, sb) for la in LA])
            row.append(logsumexp(-v / 2) + np.log((LA[1] - LA[0]) / 2.0))   # flat prior over 2 dex
        cube.append(row)
    return np.array(cube)
CT = lnL_cube('surv'); CL = lnL_cube('LCDM'); F2 = FF[::2]
print("\nmethod M (log A and sigma_b integrated as well, f grid step 0.02):")
for k in PRI:
    p = PRI[k]
    if p is None: w = np.where((F2 >= 0.05) & (F2 <= 0.30), 1.0 / F2, 0.0)
    else: w = np.exp(-0.5 * (np.log(F2 / p[0]) / p[1]) ** 2) / F2
    lw = np.log(np.where(w > 0, w / w.sum(), 1e-300))[:, None] - np.log(len(SBG))
    zT = logsumexp(lw + CT); zL = logsumexp(lw + CL)
    print(f"  {k}: ln B = {zT-zL:+.2f} (method P {resP[k]:+.2f})")
# where the lead changes sign
d = np.array([r[3] - r[2] for r in rows]); fz = [FG[i] for i in range(1, len(FG)) if np.sign(d[i]) != np.sign(d[i-1])]
print(f"\nLCDM - TC changes sign at f between: {fz}")
