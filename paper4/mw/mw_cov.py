"""Referee point B4 (third round): the ten Milky Way enclosed-mass points are not independent. Five (20-80 kpc) and the
100 kpc DESI1 point come from DESI halo-star samples, and cumulative masses from one tracer sample share their errors.
Method 1: generalised chi^2 with a correlation rho_ij = exp(-|ln r_i/r_j| / lambda) inside the DESI block (lambda = 0.5, 1, 2;
  lambda = 2 makes neighbouring points ~0.8 correlated), the other four points (Bird BHB, Bird K giants, Deason, H3) independent.
Method 2: keep one DESI point at a time (the block reduced to a single independent measurement) and refit.
Both models refitted on the same grids as the paper: TC with its wall at z_T = 0.031 (t = 0.443 Gyr, v_f = 825 km/s),
Lambda-CDM (NFW, no contraction) with M200 and c free; disc mass 6.0-7.0e10 with the same prior.  Usage: python3 mw_cov.py"""
import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')
import numpy as np, sys; sys.path.insert(0, WORK+'/xr/ad'); sys.path.insert(0, WORK+'/xr')
import adlaw as AL, traffic2 as T, mwshape as W, v1sim as V
exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'chi_new.py')).read().split('for a0 in')[0].split('G=T.G')[1])
AL.setlaw(0.862, 'adopted')
D = W.data; x = np.array([d[0] for d in D], float); m = np.array([d[1] for d in D]); e = np.array([d[2] for d in D])
desi = np.array([d[3].startswith('DESI') for d in D])
def cov(lam):
    C = np.diag(e**2)
    if lam > 0:
        for i in range(len(D)):
            for j in range(len(D)):
                if i != j and desi[i] and desi[j]: C[i, j] = e[i]*e[j]*np.exp(-abs(np.log(x[i]/x[j]))/lam)
    return C
def chi2(M, r, C, idx=None):
    v = np.interp(x, r, M)/1e11 - m
    if idx is not None: v = v[idx]; C = C[np.ix_(idx, idx)]
    return v @ np.linalg.solve(C, v)
models = {'TC': [], 'LCDM': []}
for Md in (6.0e10, 6.5e10, 7.0e10):
    pr = ((Md - 6.5e10)/0.5e10)**2
    for Mh in (1.0e12, 1.1e12, 1.2e12, 1.35e12, 1.5e12):
        S = W.build(Md, Mh, W.cD(Mh)); M, rw = v1(S, 0.443, 825.); models['TC'].append((pr, M, S['r'], f"Md {Md:.1e} M200 {Mh:.2e} wall {rw:.0f}"))
    for Mh in np.arange(0.8e12, 1.81e12, 0.1e12):
        for c in (6, 8, 10, 12, 14, 16):
            S = W.build(Md, Mh, c, ac=False); models['LCDM'].append((pr, S['Mb'] + S['Mdm'], S['r'], f"Md {Md:.1e} M200 {Mh:.2e} c {c}"))
def best(k, C, idx=None): return min((chi2(M, r, C, idx) + pr, lab) for pr, M, r, lab in models[k])
print("method 1: generalised chi^2 (DESI block correlated)")
for lam in (0.0, 0.5, 1.0, 2.0):
    C = cov(lam); bt = best('TC', C); bl = best('LCDM', C)
    print(f"  lambda {lam}: TC {bt[0]:.1f} ({bt[1]}), LCDM {bl[0]:.1f} ({bl[1]}); Delta chi^2 = {bt[0]-bl[0]:+.1f}, ln B (TC vs LCDM) = {-(bt[0]-bl[0])/2:+.2f}")
print("method 2: the DESI block reduced to one point (independent errors)")
others = list(np.where(~desi)[0]); C0 = cov(0.0); dd = []
for j in np.where(desi)[0]:
    idx = others + [j]; bt = best('TC', C0, idx); bl = best('LCDM', C0, idx); dd.append(bt[0] - bl[0])
    print(f"  keep {D[j][3]} at {D[j][0]} kpc: TC {bt[0]:.1f}, LCDM {bl[0]:.1f}; Delta chi^2 = {bt[0]-bl[0]:+.1f}")
print(f"  range of Delta chi^2: {min(dd):+.1f} to {max(dd):+.1f}; mean {np.mean(dd):+.1f}")
