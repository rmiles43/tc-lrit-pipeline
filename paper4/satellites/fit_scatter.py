"""TC-LRIT II Section 10 and Appendix C: fit the scatter of the stellar-to-halo relation instead of tabulating it.

sigma (dex) is the scatter of log M* at fixed halo mass, the parameter called SG in ml_efe.py / lcdm_strip.py:
the halo mass at fixed M* is log-normal with width sigma/2.4 and the Eddington shift -0.9 ln10 (sigma/2.4)^2.
Each model (TC with P12 survivors, Lambda-CDM) has two free parameters, the normalisation A and sigma, profiled jointly
over the 70 satellites and 12 isolated dwarfs; a shared-sigma fit is also given.

Method. Every galaxy's prediction depends only on its halo mass, so predict() is tabulated once per galaxy and model on
log10 M_h = 3.0 ... 16.0 (step 0.01). The marginal likelihood of each galaxy is then
   L_i(A, sigma) = int N(m; mu_i(A, sigma), sigma/2.4) exp(-pull_i(m)^2 / 2) dm,
evaluated two ways: (B) trapezoid on the dense grid; (C) Simpson on a 4x finer grid with the prediction (not pull^2) interpolated;
(D) direct predict() at 2000 quantiles of the halo-mass distribution, no table, at the optima.
(A) the pipeline's own 7-node Gauss-Hermite with direct predict() calls is run at the optima as a third check.
Optima are found on a grid (log A step 0.02, sigma step 0.01) and refined with Nelder-Mead.

Usage: STRIP=NONE|P08|EN21 PERI=1.0|0.5 python3 fit_scatter.py      (population M*/L, main-body photometry, slope 2.4)
"""
import os, sys, time, numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__))
STRIPv = os.environ.get('STRIP', 'NONE'); PERIv = os.environ.get('PERI', '1.0')
os.environ['STRIP'] = STRIPv; os.environ['PERI'] = PERIv
sys.argv = ['x', '0.6']
src = open(os.path.join(HERE, 'lcdm_strip.py')).read().replace(
    "exec(compile(src, 'lcdm_strip', 'exec'))",
    "src=src[:src.index('grids={')]\nexec(compile(src,'lcdm_strip','exec'))")
exec(src)
UL.clear(); UL.update(UDIRR)
GAL = SAT + FLD; NS = len(SAT)
ALPHA = 2.4
MG = np.round(np.arange(3.0, 16.0001, 0.01), 4)

# ---- stage 1: tables of predicted dispersion against log halo mass
tag = f"{STRIPv}_{PERIv}" + ('_' + os.environ['CORR'] if os.environ.get('CORR', 'mc') != 'mc' else '')
tab_file = os.path.join(HERE, f'fit_scatter_tab_{tag}.npz')
if os.path.exists(tab_file):
    T = np.load(tab_file); P = {'surv': T['surv'], 'LCDM': T['LCDM']}
else:
    t0 = time.time(); P = {}
    for mode in ('surv', 'LCDM'):
        P[mode] = np.array([[predict(n, h, d, L, Re, 10**m, mode) for m in MG] for n, h, d, L, Re, s, em, ep in GAL])
    np.savez(tab_file, surv=P['surv'], LCDM=P['LCDM'], MG=MG)
    print(f"tabulated in {time.time()-t0:.0f} s")
S = np.array([g[5] for g in GAL]); EM = np.array([g[6] for g in GAL]); EP = np.array([g[7] for g in GAL])
LOGUL = np.array([np.log10(UL.get(g[0], 2.0) * g[3]) for g in GAL])

def pullsq(pred, i): return ((pred - S[i]) / np.where(pred > S[i], EP[i], EM[i]))**2
PS = {mode: np.array([pullsq(P[mode][i], i) for i in range(len(GAL))]) for mode in P}   # pull^2 on the grid
LK = {mode: np.exp(-0.5 * PS[mode]) for mode in PS}

MGF = np.linspace(MG[0], MG[-1], 4*(len(MG)-1)+1)
PSF = {}
for mode in PS:
    pf = np.array([np.interp(MGF, MG, P[mode][i]) for i in range(len(GAL))])
    PSF[mode] = np.exp(-0.5*((pf - S[:, None]) / np.where(pf > S[:, None], EP[:, None], EM[:, None]))**2)
from scipy.integrate import simpson
def m2lnL_each(mode, logA, sig, method='B'):
    m0 = 10 + (LOGUL - logA) / ALPHA
    if sig <= 0:
        return np.array([np.interp(m0[i], MG, PS[mode][i]) for i in range(len(GAL))])
    sm = sig / ALPHA; mu = m0 - 0.9 * np.log(10) * sm**2
    if method == 'B':
        w = np.exp(-0.5 * ((MG[None, :] - mu[:, None]) / sm)**2) / (np.sqrt(2*np.pi) * sm)
        like = np.trapezoid(w * LK[mode], MG, axis=1)
    else:
        w = np.exp(-0.5 * ((MGF[None, :] - mu[:, None]) / sm)**2) / (np.sqrt(2*np.pi) * sm)
        like = simpson(w * PSF[mode], x=MGF, axis=1)
    return -2 * np.log(np.maximum(like, 1e-300))

def tot(mode, logA, sig, method='B', sel=slice(None)): return m2lnL_each(mode, logA, sig, method)[sel].sum()

def profile(mode, method='B', sig_fixed=None):
    LA = np.arange(3.0, 10.5001, 0.02)
    SG = [sig_fixed] if sig_fixed is not None else np.round(np.arange(0.0, 3.0001, 0.02), 3)
    best = (np.inf, None, None); prof = {}
    for sg in SG:
        vals = [tot(mode, la, sg, method) for la in LA]; k = int(np.argmin(vals))
        prof[sg] = (vals[k], LA[k])
        if vals[k] < best[0]: best = (vals[k], LA[k], sg)
    if sig_fixed is None:
        f = lambda x: tot(mode, x[0], abs(x[1]), method)
        r = minimize(f, [best[1], best[2]], method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-4})
        nm = (r.fun, r.x[0], abs(r.x[1]))
    else:
        r = minimize(lambda x: tot(mode, x[0], sig_fixed, method), [best[1]], method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-4})
        nm = (r.fun, r.x[0], sig_fixed)
    return best, nm, prof

def interval(prof, chimin):
    s = np.array(sorted(prof)); v = np.array([prof[k][0] for k in s]); ok = s[v <= min(chimin, v.min()) + 1.0]
    return ok.min(), ok.max()

print(f"STRIP={STRIPv} PERI={PERIv}: {NS} satellites + {len(GAL)-NS} isolated dwarfs; sigma = scatter of log M* at fixed halo mass")
RES = {}
for mode, lab in (('surv', 'TC'), ('LCDM', 'LCDM')):
    gB, nmB, profB = profile(mode, 'B')
    gC, nmC, profC = (gB, nmB, profB) if os.environ.get('FAST') else profile(mode, 'C')
    lo, hi = interval(profB, nmB[0])
    RES[mode] = (nmB, profB)
    print(f"{lab:5s} best: -2lnL = {nmB[0]:.2f} at log A = {nmB[1]:.3f}, sigma = {nmB[2]:.3f} (1-sigma range {lo:.2f}-{hi:.2f})"
          f" | grid {gB[0]:.2f} at ({gB[1]:.2f}, {gB[2]:.2f}) | Simpson 4x {nmC[0]:.2f} at ({nmC[1]:.3f}, {nmC[2]:.3f})")
    e = m2lnL_each(mode, nmB[1], nmB[2]); print(f"       at best: satellites {e[:NS].sum():.1f}, isolated {e[NS:].sum():.1f}, faint isolated (L<1e6) {e[NS:][[g[3] < 1e6 for g in FLD]].sum():.1f}")

print("\nprofile -2lnL (A refitted) against sigma:   sigma   TC    LCDM   LCDM-TC")
for sg in sorted(RES['surv'][1]):
    if round(sg*100) % 10 == 0 and (sg <= 2.0 or round(sg*100) % 50 == 0):
        a = RES['surv'][1][sg][0]; b = RES['LCDM'][1][sg][0]; print(f"   {sg:4.1f}  {a:7.1f} {b:7.1f}  {b-a:+6.1f}")

# shared sigma: one value for both models (the scatter is a property of galaxy formation, not of the gravity law)
sh = {sg: RES['surv'][1][sg][0] + RES['LCDM'][1][sg][0] for sg in RES['surv'][1]}
sgs = min(sh, key=sh.get)
print(f"\nshared sigma (joint fit to both models' likelihood): {sgs:.2f}; there TC {RES['surv'][1][sgs][0]:.1f}, LCDM {RES['LCDM'][1][sgs][0]:.1f}, LCDM-TC {RES['LCDM'][1][sgs][0]-RES['surv'][1][sgs][0]:+.1f}")

t, l = RES['surv'][0][0], RES['LCDM'][0][0]; n = len(GAL)
print(f"\nseparate sigma, 2 parameters each: Delta(-2lnL) = LCDM - TC = {l-t:+.1f}; dAIC = dBIC = {l-t:+.1f};"
      f" with P12 as one extra TC parameter: dAIC = {l-t-2:+.1f}, dBIC = {l-t-np.log(n):+.1f} (ln {n} = {np.log(n):.2f})")

# check (A): the pipeline's own 7-node Hermite with direct predict() calls, at each model's optimum
xh, wh = np.polynomial.hermite_e.hermegauss(7); wh = wh / wh.sum()
for mode, lab in (() if os.environ.get('FAST') else (('surv', 'TC'), ('LCDM', 'LCDM'))):
    _, la, sg = RES[mode][0]; A = 10**la; t_ = 0.0
    for i, (nn, h, d, L, Re, s, em, ep) in enumerate(GAL):
        U = UL.get(nn, 2.0); m0 = 10 + np.log10(U*L/A)/ALPHA; sm = sg/ALPHA; mu = m0 - 0.9*np.log(10)*sm**2
        pr = np.array([predict(nn, h, d, L, Re, 10**m, mode) for m in mu + sm*xh])
        t_ += -2*np.log(max(np.sum(wh*np.exp(-0.5*np.array([J.pull(p, s, em, ep) for p in pr])**2)), 1e-300))
    print(f"check (A) 7-node Hermite, direct predict, at the {lab} optimum: {t_:.2f} (dense grid {RES[mode][0][0]:.2f})")

# check (D): direct predict() at 2000 quantiles of the halo-mass distribution (no table, no quadrature rule)
from scipy.stats import norm
q = norm.ppf((np.arange(2000) + 0.5) / 2000)
for mode, lab in (() if os.environ.get('FAST') else (('surv', 'TC'), ('LCDM', 'LCDM'))):
    _, la, sg = RES[mode][0]; A = 10**la; t_ = 0.0
    for i, (nn, h, d, L, Re, s, em, ep) in enumerate(GAL):
        U = UL.get(nn, 2.0); m0 = 10 + np.log10(U*L/A)/ALPHA; sm = sg/ALPHA; mu = m0 - 0.9*np.log(10)*sm**2
        pr = np.array([predict(nn, h, d, L, Re, 10**m, mode) for m in mu + sm*q])
        t_ += -2*np.log(max(np.mean(np.exp(-0.5*np.array([J.pull(p, s, em, ep) for p in pr])**2)), 1e-300))
    print(f"check (D) 2000 quantiles, direct predict, at the {lab} optimum: {t_:.2f} (dense grid {RES[mode][0][0]:.2f})")

# check: reproduce the tabulated fixed-sigma rows of Section 11 (grid of log A as in lcdm_strip.py: logspace(6.5, 9.5, 13))
print("\nfixed-sigma check against strip_runs (A on the 13-point grid, 7-node Hermite equivalent via the table):")
for sg in (0.0, 0.3, 0.6, 1.0):
    r = []
    for mode in ('surv', 'LCDM'):
        vals = [(tot(mode, la, sg, 'B'), la) for la in np.linspace(6.5, 9.5, 13)]; v, la = min(vals)
        e = m2lnL_each(mode, la, sg); r.append((e[:NS].sum(), e[NS:].sum(), v))
    print(f"   {sg:.1f}: exact quadrature: TC {r[0][0]:.0f} + {r[0][1]:.1f} = {r[0][2]:.0f} | LCDM {r[1][0]:.0f} + {r[1][1]:.1f} = {r[1][2]:.0f} | lead {r[1][2]-r[0][2]:+.0f}")
