"""Second-method check of the observable columns of p12_predictions_fit.py (FIT=scat): random halo draws and random
scatter draws in place of the quantile grids. Usage: python3 p12_obs_check.py"""
import os, sys, numpy as np
os.environ['FIT'] = 'scat'; os.environ['NQ'] = '400'
HERE = '/home/claude/work/pipeline/paper4/satellites'; os.chdir(HERE)
__file__ = os.path.join(HERE, 'p12_predictions_fit.py'); src = open('p12_predictions_fit.py').read(); src = src[:src.index('print(f"FIT={FIT}')]
sys.argv = ['x']; exec(compile(src, 'p12fit', 'exec'))
rng = np.random.default_rng(9)
for row in NEW[:3]:
    n, L, Re, U, h, d = row; run(n, L, Re, U, h, d); qo = dict(OBS)
    # second method: random halo draws from the same distribution (inverse CDF on a uniform), random scatter draws
    for mode, la in (('surv', PAR['TC'][0]), ('LCDM', PAR['LCDM'][0])):
        w = 10**(-0.9*MGE)*np.exp(-0.5*((np.log10(U*L) - la - 2.39*(MGE - 10))/SGE)**2)/SGE; c = np.cumsum(w); c /= c[-1]
        ms = 10**np.interp(rng.random(1500), c, MGE)
        v = np.array([predict(n, h, d, L, Re, Mp, mode) for Mp in ms])
        o = np.sqrt(v**2 + SBF**2)*(1 + SCATF*rng.standard_normal(1500))
        k = 'TC' if mode == 'surv' else 'LCDM'
        print(f"{n:17s} {k:4s}: quantile grid {qo[k][0]:.2f} ({qo[k][1]:.2f}-{qo[k][2]:.2f}) | random draws {np.median(o):.2f} ({np.percentile(o,16):.2f}-{np.percentile(o,84):.2f})", flush=True)
