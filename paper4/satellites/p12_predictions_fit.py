"""TC-LRIT II Section 10 and Appendix C: advance predictions of P12 at each model's fitted normalisation and scatter (fit_scatter.py,
fit_scatter_floor.py), instead of the shared A = 1e8 and 0.6 dex of p12_predictions.py.
FIT=floor : scatter + 22% error floor fitted (adopted):  TC log A 7.698, sigma 1.128; LCDM log A 7.436, sigma 1.255
FIT=scatter: scatter alone fitted:                       TC log A 5.830, sigma 1.663; LCDM log A 5.094, sigma 1.867
FIT=adopted: ELVES scatter, rotation of every dwarf, shared binary dispersion (fit_shared_all.out): TC log A 6.207; LCDM 5.895
FIT=scat   : adopted since round 2: per-galaxy apertures and a shared intrinsic scatter f = 0.186, sigma_b = 1.811 (fit_shared_scat_apgal_pred.out): TC log A 6.904; LCDM 6.596
FIT=elves  : earlier noise model (fit_noise.py): ELVES growing scatter, slope 2.39, TC log A 6.347; LCDM log A 6.128
             (fitted binary dispersions 0 and 0.91 km/s are measurement effects and are not added to these intrinsic values)
The floor describes measurement noise, so it widens what a measurement would show but not the model's spread; the ranges
below are the model's (halo-mass) 16-84% range only. Halo masses: NQ stratified quantiles of the log-normal (default 400).
Usage: FIT=floor NQ=400 python3 p12_predictions_fit.py"""
import os, sys, numpy as np
from scipy.stats import norm
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'p12_predictions.py')).read()
src = src[:src.index('print(f"Adopted model')]
exec(compile(src, 'p12_core', 'exec'))
FIT = os.environ.get('FIT', 'floor'); NQ = int(os.environ.get('NQ', '400'))
PAR = {'floor': {'TC': (7.698, 1.128), 'LCDM': (7.436, 1.255)}, 'scatter': {'TC': (5.830, 1.663), 'LCDM': (5.094, 1.867)},
       'elves': {'TC': (6.347, None), 'LCDM': (6.128, None)},
       'adopted': {'TC': (6.207, None), 'LCDM': (5.895, None)},       # fit_shared_all.out: no intrinsic scatter, shared sigma_b = 0
       'scat': {'TC': (6.904, None), 'LCDM': (6.596, None)}}[FIT]      # fit_shared_scat_apgal_pred.out (adopted since round 2)
SCATF, SBF = (0.186, 1.811) if FIT == 'scat' else (0.0, 0.0)          # shared intrinsic scatter and binary dispersion
q = norm.ppf((np.arange(NQ) + 0.5) / NQ)
MGE = np.arange(8.0, 14.0, 0.002); SGE = 0.02 + 0.47*np.clip(11.894 - MGE, 0, None)
def masses(L, U, la, sg):
    if sg is None:   # ELVES growing scatter at slope 2.39, occupation floor 10^8 (fit_noise.py, adopted)
        w = 10**(-0.9*MGE)*np.exp(-0.5*((np.log10(U*L) - la - 2.39*(MGE - 10))/SGE)**2)/SGE
        c = np.cumsum(w); c /= c[-1]; return 10**np.interp(norm.cdf(q), c, MGE)
    m0 = 10 + np.log10(U*L/10**la)/ALPHA; sm = sg/ALPHA; return 10**(m0 - 0.9*np.log(10)*sm**2 + sm*q)
def pct(v): return np.percentile(v, [50, 16, 84])
def run(n, L, Re, U, h, d):
    UL[n] = U
    laT, sT = PAR['TC']; laL, sL = PAR['LCDM']
    p12 = []; tca = []; B = []; surv = []; fs = []
    for Mp in masses(L, U, laT, sT):
        c = cDM(Mp); rt = rjac(Mp, c, d, h); f, sB, rf = methodB_U(L, U, Re, rt, Mp, c)
        surv.append(f > 0); fs.append(f); B.append(sB); p12.append(predict(n, h, d, L, Re, Mp, 'surv'))
    tca = predict(n, h, d, L, Re, 1e10, 'TC')
    lc = [predict(n, h, d, L, Re, Mp, 'LCDM') for Mp in masses(L, U, laL, sL)]
    OBS.clear(); OBS.update(TC=obsq(p12), LCDM=obsq(lc))
    return np.mean(surv), np.mean(fs), pct(p12), pct(B), tca, pct(lc)
OBS = {}
def obsq(v):   # observable dispersion: binaries and the shared intrinsic scatter added to each model's intrinsic prediction
    v = np.asarray(v); z = norm.ppf((np.arange(50) + 0.5)/50)
    return pct((np.sqrt(v[:, None]**2 + SBF**2)*(1 + SCATF*z[None, :])).ravel())
print(f"FIT={FIT} ({PAR}); NQ={NQ}; dispersions in km/s, median (16-84%) over each model's halo distribution")
print(f"{'Galaxy':17s} {'P(surv)':>7s} {'E[f]':>5s} | {'TC, P12 (Jeans)':>18s} {'TC, P12 (4/3 R_e)':>18s} {'TC alone':>8s} {'LCDM':>18s}")
f3 = lambda t: f"{t[0]:5.1f} ({t[1]:.1f}-{t[2]:.1f})"
for lab, rows_ in (('advance', NEW), ('check', [(n, L, Re, U, h, d) for n, L, Re, U, h, d, s in CHECK])):
    print(f"-- {lab}")
    for n, L, Re, U, h, d in rows_:
        ps, fs, a, b, t, l = run(n, L, Re, U, h, d)
        extra = f" | observed {[x for x in CHECK if x[0] == n][0][6]:.1f}" if lab == 'check' else ''
        print(f"{n:17s} {ps:7.2f} {fs:5.2f} | {f3(a):>18s} {f3(b):>18s} {t:8.1f} {f3(l):>18s}{extra}", flush=True)
        if SCATF > 0: print(f"{'':17s} observable, with binaries ({SBF} km/s) and intrinsic scatter ({SCATF}): TC {f3(OBS['TC'])}, LCDM {f3(OBS['LCDM'])}", flush=True)
