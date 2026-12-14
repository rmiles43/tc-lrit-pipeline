"""Second-method check of fit_noise.py at its optimum: no table, no trapezoid. For each galaxy the halo-mass distribution
p(m | M*) is built on its own grid (step 0.002 dex, from MMIN), 1000 halo masses are taken at its quantiles, and predict()
is called directly; the likelihood is the mean of exp(-pull^2/2) with sigma_obs^2 = sigma_pred^2 + sigma_b^2.
Usage: SCAT=elves MMIN=8.0 CUT=pace python3 fit_noise_check.py  TC_logA TC_sb  LCDM_logA LCDM_sb   (Jeans estimator)"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
args = [float(a) for a in sys.argv[1:5]]
os.environ['STRIP'] = 'NONE'; os.environ['PERI'] = '1.0'
s = open(os.path.join(HERE, 'fit_scatter.py')).read(); s = s[:s.index('print(f"STRIP={STRIPv}')]
sys.argv = ['x']; exec(s)
SCAT = os.environ.get('SCAT', 'elves'); MMIN = float(os.environ.get('MMIN', '8.0')); CUT = os.environ.get('CUT', 'pace')
ALPHA = 2.39 if SCAT == 'elves' else 2.4
TIDAL = {'Antlia II', 'Bootes III', 'Crater II'}
mg = np.arange(MMIN, 14.0, 0.002); sig = 0.02 + 0.47*np.clip(11.894 - mg, 0, None)
q = (np.arange(1000) + 0.5)/1000
out = {}
for mode, la, sb in (('surv', args[0], args[1]), ('LCDM', args[2], args[3])):
    tot = 0.0
    for (n, h, d, L, Re, s_, em, ep) in GAL:
        if CUT == 'pace' and n in TIDAL: continue
        logMs = np.log10(UL.get(n, 2.0)*L)
        w = 10**(-0.9*mg)*np.exp(-0.5*((logMs - la - ALPHA*(mg - 10))/sig)**2)/sig
        cdf = np.cumsum(w); cdf /= cdf[-1]; ms = np.interp(q, cdf, mg)
        pr = np.sqrt(np.array([predict(n, h, d, L, Re, 10**m, mode) for m in ms])**2 + sb**2)
        tot += -2*np.log(max(np.mean(np.exp(-0.5*np.array([J.pull(p, s_, em, ep) for p in pr])**2)), 1e-300))
    out[mode] = tot
    print(f"{mode}: -2lnL {tot:.2f} (log A {la}, sigma_b {sb})", flush=True)
print(f"LCDM - TC = {out['LCDM'] - out['surv']:+.2f}")
