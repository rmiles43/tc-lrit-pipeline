"""Paper I, Appendix F: Planck 2018 + DESI DR2 profile in the plate's formation time, from the Colab run of
Paper1_Planck_fit_v3.ipynb v3.3 (paper1_results_v3.json, 2026-12-11).

Recomputes, without Colab:
  1. that every fit is a finished v3.3 fit (provenance tag, run time);
  2. Delta chi2 (plate at the physical a_f - LCDM), with the likelihoods alone and with Planck's A_planck prior;
  3. the minimiser noise: spread of the fits that are physically the same as the physical a_f (LCDM, physical, -7, -6);
  4. the 95% bound (Delta chi2 = 4 crossing) for the lowest and highest of those fits as reference, two chi2
     definitions and two interpolations (linear in Delta chi2 and in its square root);
  5. a cross-check: a profiled Delta chi2 cannot exceed the fixed-parameter estimate (TT/TE/EE, Planck-like noise,
     MANIFEST "Planck-fit notebook v3.1") at the same a_f.
The stored 'chi2' of run v3 is the likelihoods' sum plus the A_planck Gaussian prior plus a constant (the uniform
priors); both are checked.
"""
import json
import numpy as np

R = json.load(open('paper1_results_v3.json'))
PROV = 'TC-LRIT Paper I notebook v3.3'
LIKES = ['planck_2018_lowl.TT', 'planck_2018_lowl.EE_sroll2', 'planck_2018_highl_plik.TTTEEE_lite_native',
         'planck_2018_lensing.native', 'bao.desi_dr2']
P = R['profile']
fits = {'lcdm': R['lcdm'], 'tc_physical': R['tc_physical'], **{'profile ' + k: v for k, v in P.items()}}

print('1. fits (all must be finished v3.3 fits)')
for k, v in fits.items():
    ok = v.get('provenance') == PROV and v.get('minutes', 0) >= 1
    print(f'   {k:15s} {"ok" if ok else "NOT A v3.3 FIT"}  started {v["started"]} UTC  {v["minutes"]:5.1f} min  '
          f'{v["n_evals"]:3d} evals (best of {v["n_starts"]})')
    assert ok
print('   likelihoods:', ', '.join(R['likelihoods'].values()), '| tau prior:', R['tau_prior'])

def like(v): return sum(v['chi2__' + k] for k in LIKES)
def aprior(v): return ((v['A_planck'] - 1.) / 0.0025) ** 2
DEF = {'likelihoods + A_planck prior': lambda v: like(v) + aprior(v), 'likelihoods only': like}
const = [v['chi2'] - like(v) - aprior(v) for v in fits.values()]
print(f'   stored chi2 - (likelihoods + A_planck prior) = {np.mean(const):.2f} +- {np.ptp(const):.2f} (constant: uniform priors)')

print('\n2. plate at the physical a_f (log10 a_f = %.2f) vs LCDM' % R['log10af_phys'])
for name, f in DEF.items():
    print(f'   {name:30s}: Delta chi2 = {f(R["tc_physical"]) - f(R["lcdm"]):+.3f}')
print('   chi2 by likelihood (LCDM, physical):')
for k in LIKES:
    print(f'     {k:45s} {R["lcdm"]["chi2__" + k]:9.3f} {R["tc_physical"]["chi2__" + k]:9.3f}')
print(f'     A_planck prior                                {aprior(R["lcdm"]):9.3f} {aprior(R["tc_physical"]):9.3f}'
      f'   (A_planck {R["lcdm"]["A_planck"]:.5f}, {R["tc_physical"]["A_planck"]:.5f})')

xs = sorted(float(k) for k in P)
def crossing(ys, f):
    ys = np.asarray(ys)
    for i in range(1, len(xs)):
        if (ys[i:] >= 4).all() and ys[i - 1] < 4:
            a, b = f(max(ys[i - 1], 0.)), f(ys[i])
            return xs[i - 1] + (f(4.) - a) * (xs[i] - xs[i - 1]) / (b - a)
    return None

print('\n3-4. minimiser noise and the 95% bound')
allc = []
for name, f in DEF.items():
    eq = {k: f(fits[k]) for k in ('lcdm', 'tc_physical', 'profile -7.0', 'profile -6.0')}
    print(f'   [{name}] equivalent fits:', {k: round(v, 2) for k, v in eq.items()}, f' spread (noise) {np.ptp(list(eq.values())):.2f}')
    for lab, ref in (('lowest', min(eq.values())), ('highest', max(eq.values()))):
        ys = [f(P[str(x)]) - ref for x in xs]
        c = [crossing(ys, lambda d: d), crossing(ys, np.sqrt)]; allc += c
        bracket = [(xs[i - 1], xs[i]) for i in range(1, len(xs)) if ys[i - 1] < 4 <= ys[i]]
        print(f'     ref {lab:7s}: ' + '  '.join(f'{x:g}:{y:6.2f}' for x, y in zip(xs, ys)))
        print(f'                  crossing between grid points {bracket[-1]}; linear {c[0]:.3f}, sqrt {c[1]:.3f}')
lo, hi = min(allc), max(allc)
print(f'   95% bound on log10 a_f over all choices: {lo:.2f} to {hi:.2f}; conservative log10 a_f < {np.ceil(hi * 10) / 10:.1f}')
for l in (round(lo, 2), round(hi, 2), np.ceil(hi * 10) / 10):
    print(f'     log10 a_f = {l:6.2f}: w0 = a_f^3/4 = {10 ** (3 * l) / 4:.1e}')
print(f'   physical log10 a_f = {R["log10af_phys"]}: {np.ceil(hi * 10) / 10 - R["log10af_phys"]:.1f} decades inside the bound')

print('\n5. cross-check: profiled Delta chi2 <= fixed-parameter estimate (TT/TE/EE, Planck-like noise)')
FIXED = {-5.5: 2.67, -5.0: 34.1}         # MANIFEST, notebook v3.1 validation (fixed LCDM parameters)
f = DEF['likelihoods + A_planck prior']; ref = min(f(fits[k]) for k in ('lcdm', 'tc_physical', 'profile -7.0', 'profile -6.0'))
for x, est in FIXED.items():
    d = f(P[str(x)]) - ref; dcmb = P[str(x)]['chi2__planck_2018_highl_plik.TTTEEE_lite_native'] - R['lcdm']['chi2__planck_2018_highl_plik.TTTEEE_lite_native']
    print(f'   log10 a_f = {x}: profiled {d:6.2f} (high-l plik {dcmb:+6.2f}) <= fixed-parameter {est:5.1f}: {d <= est}')
    assert d <= est
