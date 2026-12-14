"""TC-LRIT II Figure 4 data at the adopted model (fit_noise.py: ELVES scatter at slope 2.39, Pace et al. tidal cut, each galaxy's
spectroscopic aperture, rotation of every dwarf with ln B_rot > 1, k = 1/3, and one binary dispersion and one intrinsic scatter
shared by both models). For every galaxy and model: the median predicted observed dispersion,
sqrt(sigma_pred^2 + sigma_b^2), over the halo-mass distribution p(m | M*), and its 16-84% range; the observed dispersion
(rotation-corrected where the rule applies) and its errors. Two medians are computed (weighted on the 0.01-dex table;
1000 direct halo-mass quantiles with predict() for a 10-galaxy subset) as a check. Writes fig_dwarfs_adopted.npz."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
AP = ("Fornax:1000000;Leo I:1000000;NGC 147:1000000;NGC 185:1000000;Draco:1000000;VV 124:1000000;Andromeda II:2.34;"
      "IC 1613:1.09;NGC 6822:1.44;Cassiopeia III:1.30;Andromeda VII:1.59;Andromeda XXI:1.59;Andromeda XXV:2.01")
os.environ.update(EST='apgal', APGAL=AP, BIN='fit', CUT='none', SCAT='elves', MMIN='8.0', ROT='1', ROTALL='1', SCATINT='pred')
s = open(os.path.join(HERE, 'fit_noise.py')).read(); s = s[:s.index('print(f"EST=')]
__file__ = os.path.join(HERE, 'fit_noise.py'); exec(s)
PAR = {'surv': (6.904, 1.811), 'LCDM': (6.596, 1.811)}        # fit_shared_scat_apgal_pred.out: per-galaxy apertures, shared
FSC = 0.186                                                    # intrinsic scatter f = 0.186 and sigma_b = 1.811 km/s (adopted)
TIDAL = {'Antlia II', 'Bootes III', 'Crater II'}
APD = {it.rsplit(':', 1)[0]: float(it.rsplit(':', 1)[1]) for it in AP.split(';')}
out = {'name': np.array([g[0] for g in GAL]), 'L': np.array([g[3] for g in GAL]), 'iso': np.array([i >= NS for i in range(len(GAL))]),
       'tidal': np.array([g[0] in TIDAL for g in GAL]), 'obs': S.copy(), 'em': EM.copy(), 'ep': EP.copy(), 'f': FSC}
def wq(v, w, q): o = np.argsort(v); c = np.cumsum(w[o]); c /= c[-1]; return np.interp(q, c, v[o])
for mode, (la, sb) in PAR.items():
    w = weights(la, 0.0); po = np.sqrt(P[mode]**2 + sb**2)
    q = np.array([[wq(po[i], w[i]*np.gradient(MG), x) for x in (0.5, 0.16, 0.84)] for i in range(len(GAL))])
    out[f'{mode}_med'], out[f'{mode}_lo'], out[f'{mode}_hi'] = q[:, 0], q[:, 1], q[:, 2]
# check: direct quantiles for a subset
from scipy.stats import norm
mg = np.arange(8.0, 14.0, 0.002); sig = 0.02 + 0.47*np.clip(11.894 - mg, 0, None); qq = (np.arange(1000) + 0.5)/1000
maxd = 0.0
for i in list(range(0, NS, 9)) + list(range(NS, len(GAL), 2)):
    n, h, d, L, Re, s_, em, ep = GAL[i]
    for mode, (la, sb) in PAR.items():
        ww = 10**(-0.9*mg)*np.exp(-0.5*((LOGUL[i] - la - ALPHA*(mg - 10))/sig)**2)/sig
        c = np.cumsum(ww); c /= c[-1]; ms = np.interp(qq, c, mg)
        if n in APD and APD[n] < 100: continue        # aperture galaxies: the table route only (checked in fit_noise_check.py)
        med = np.median(np.sqrt(np.array([predict(n, h, d, L, Re, 10**m, mode) for m in ms])**2 + sb**2))
        maxd = max(maxd, abs(med/out[f'{mode}_med'][i] - 1))
print(f"check: direct-quantile medians agree with the table medians to {100*maxd:.1f}% (worst of 2 x {len(range(0,NS,9))+len(range(NS,len(GAL),2))} galaxies)")
# goodness-of-fit outliers (outside the central 98% of the predictive distribution) from gof_dwarfs_scat.out
import re
for line in open(os.path.join(HERE, 'gof_dwarfs_scat.out')):
    m = re.match(r"(TC|LCDM)\s.*galaxies outside the central 98%: (.*)$", line.strip())
    if m:
        key = 'surv' if m.group(1) == 'TC' else 'LCDM'
        out[f'{key}_out'] = np.array([x.strip() for x in m.group(2).split(',') if x.strip() and x.strip() != 'none'] or [''])
np.savez(os.path.join(HERE, 'fig_dwarfs_adopted.npz'), **out)
r = {m: out[f'{m}_med']/out['obs'] for m in PAR}
for m in PAR:
    k = ~out['tidal']
    print(f"{m}: median pred/obs satellites {np.median(r[m][k & ~out['iso']]):.2f}, isolated {np.median(r[m][out['iso']]):.2f}")
print('saved fig_dwarfs_adopted.npz')
