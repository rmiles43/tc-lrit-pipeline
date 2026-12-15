"""TC-LRIT II Section 10 and Appendix C, sensitivity: fit the stellar-to-halo scatter sigma together with a fractional error floor f
on each measured dispersion (errors -> sqrt(err^2 + (f s)^2)), normalisation A refitted; Gaussian normalisation included.
Same tables and integral as fit_scatter.py (trapezoid on log M_h step 0.01). Two optimisers: grid then Nelder-Mead.
Usage: STRIP=NONE PERI=1.0 python3 fit_scatter_floor.py   (needs fit_scatter_tab_<STRIP>_<PERI>.npz)"""
import os, sys, numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(HERE, 'fit_scatter.py')).read(); s = s[:s.index('print(f"STRIP={STRIPv}')]
exec(s)
EM0, EP0 = EM.copy(), EP.copy()
def tot_fl(mode, la, sg, f):
    em = np.sqrt(EM0**2 + (f*S)**2); ep = np.sqrt(EP0**2 + (f*S)**2)
    lk = np.exp(-0.5*((P[mode] - S[:, None]) / np.where(P[mode] > S[:, None], ep[:, None], em[:, None]))**2)
    m0 = 10 + (LOGUL - la)/ALPHA
    if sg <= 1e-6: like = np.array([np.interp(m0[i], MG, lk[i]) for i in range(len(GAL))])
    else:
        sm = sg/ALPHA; mu = m0 - 0.9*np.log(10)*sm**2
        w = np.exp(-0.5*((MG[None, :] - mu[:, None])/sm)**2)/(np.sqrt(2*np.pi)*sm)
        like = np.trapezoid(w*lk, MG, axis=1)
    return (-2*np.log(np.maximum(like, 1e-300)) + 2*np.log(np.sqrt(em*ep)/np.sqrt(EM0*EP0))).sum()
print(f"STRIP={STRIPv} PERI={PERIv}: -2lnL relative to the f = 0 normalisation (comparable with fit_scatter.py)")
R = {}
for mode, lab in (('surv', 'TC'), ('LCDM', 'LCDM')):
    best = (np.inf,)
    for f in np.arange(0, 0.601, 0.05):
        for sg in np.arange(0, 2.51, 0.1):
            r = minimize(lambda x: tot_fl(mode, x[0], sg, f), [7.0 if sg < 1 else 5.5], method='Nelder-Mead', options={'xatol': 1e-3})
            if r.fun < best[0]: best = (r.fun, r.x[0], sg, f)
    nm = minimize(lambda x: tot_fl(mode, x[0], abs(x[1]), abs(x[2])), best[1:], method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-4, 'maxiter': 4000})
    R[mode] = (nm.fun, nm.x[0], abs(nm.x[1]), abs(nm.x[2]))
    # floor only (sigma fixed at 0, 0.3) for reference
    fl = {sg: min(minimize(lambda x: tot_fl(mode, x[0], sg, abs(x[1])), [best[1], 0.3], method='Nelder-Mead').fun for _ in [0]) for sg in (0.0, 0.3)}
    print(f"{lab:5s}: grid {best[0]:.2f} at (logA {best[1]:.2f}, sigma {best[2]:.1f}, f {best[3]:.2f}) | Nelder-Mead {nm.fun:.2f} at (logA {nm.x[0]:.3f}, sigma {abs(nm.x[1]):.3f}, f {abs(nm.x[2]):.3f})"
          f" | floor only, sigma 0: {fl[0.0]:.2f}; sigma 0.3: {fl[0.3]:.2f}")
d = R['LCDM'][0] - R['surv'][0]; n = len(GAL)
print(f"3 parameters each: LCDM - TC = {d:+.1f}; with P12 as an extra TC parameter dAIC {d-2:+.1f}, dBIC {d-np.log(n):+.1f}")
