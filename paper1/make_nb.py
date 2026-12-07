import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import json

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# Paper I (v3): the full Planck + DESI fit with the plate's own equation of state

Continue from the install cells (CAMB, Cobaya and classy installed).

**What this does**
1. Patches CLASS so that its `fld` fluid **is** the plate. It uses the exact closed-lattice solution, not the small-w approximation:
   - u = (y − 1)/y = u₀ a⁻³ with y = D/D₀, and formation at the causal limit y = 2, so u₀ = a_f³/2;
   - w = (y − 1 − ln y)/ln y, c_s² = y − 1, ρ ∝ ln y (exact; w → u/2, c_s² → u at late times);
   - before formation, a < a_f, the charge is in the bath: w = c_s² = 1/3.

   The model has one extra parameter, **log10 a_f**. The relation is w₀ = a_f³/4, so:
   - the paper's formation model (z_f = 3.6 × 10¹⁵) is log10 a_f = −15.55, with w₀ = 5 × 10⁻⁴⁸;
   - the small-scale bound (w₀ = 6.5 × 10⁻²³) is a_f = 6.4 × 10⁻⁸;
   - the BAO-only bound (w₀ = 1.3 × 10⁻¹³) is a_f = 8 × 10⁻⁵.
2. Checks the patch: at the physical a_f the plate must reproduce ΛCDM's spectra.
3. Runs the Planck 2018 likelihoods (low-ℓ TT, low-ℓ EE, high-ℓ plik-lite TTTEEE, lensing) with DESI DR2 BAO in Cobaya:
   - a ΛCDM best fit;
   - the TC best fit at the physical a_f;
   - a profile over log10 a_f, which gives the Planck bound on a_f, and hence on w₀.
4. Writes `paper1_results.json` and `paper1_profile.png`. **Upload both back to the chat.**

**v3:** reference model and fits now use Planck's 2018 baseline (best-fit values from CLASS's `base_2018_plikHM_TTTEEE_lowl_lowE_lensing.ini`, one 0.06 eV neutrino).

**v2 fixes:** the sound speed is now computed from w at every use, which makes it thread-safe (v1 could hand CLASS a stale c_s² = 1 when setting initial conditions). Errors are caught and saved in the JSON, and a diagnostic splits the CLASS check by ℓ and against a plain w = 0 fluid.

**Start from the clone cell again:** the patch must go onto a fresh copy of CLASS.

Both models use Newtonian gauge and linear lensing (`non_linear: none`), so the comparison is like for like. This is needed because CLASS's halofit P(k) would omit the fld component.

Runtime is about 2–3 h with `QUICK = False` and about 45 min with `QUICK = True`.""")

code("""%%bash
set -e
cd /content
rm -rf class_public
git clone --depth 1 https://github.com/lesgourg/class_public.git
cd class_public && git log -1 --format='CLASS commit %h %cd'""")

code(r'''# ---- Patch CLASS: fld = TC-LRIT plate when wa_fld > 999 (wa_fld = 1000 - log10 a_f) ----
import re, pathlib
root = pathlib.Path('/content/class_public')
bg  = root/'source'/'background.c'
pt  = root/'source'/'perturbations.c'
hdr = root/'include'/'background.h'

PLATE_C = r"""
/* ===== TC-LRIT plate (Paper I): exact closed-lattice solution ===== */
#include <math.h>
static void tc_plate(double a, double log10af, double *w, double *dwda, double *integral, double *cs2) {
  double af = pow(10., log10af);
  double u0 = 0.5*af*af*af;          /* u = (y-1)/y = u0 a^-3, y = 2 at formation */
  double L1 = -log1p(-u0);           /* ln y today */
  if (a < af) {                      /* before formation: charge in the bath */
    *w = 1./3.; *dwda = 0.; *cs2 = 1./3.;
    *integral = log(log(2.)/L1) + 4.*log(af/a);
    return;
  }
  double u = u0/(a*a*a);
  double L = -log1p(-u), dwdu;
  if (u < 1.e-3) { *w = 0.5*u + 5.*u*u/12.; dwdu = 0.5 + 5.*u/6.; }
  else { double y = 1./(1.-u); *w = (y-1.-L)/L; dwdu = (y*L - y + 1.)/(y*L*L)*y*y; }
  *dwda = dwdu*(-3.*u/a);
  *cs2 = u/(1.-u);
  *integral = log(L/L1);             /* int_a^1 3(1+w) dln a = ln(rho(a)/rho_0), rho ∝ ln y */
}
static double tc_w_of_u(double u){ if(u<1e-3) return 0.5*u+5.*u*u/12.; double y=1./(1.-u),L=-log1p(-u); return (y-1.-L)/L; }
double tc_cs2_of_w(double w){      /* c_s^2 = y-1 as a function of w: thread-safe, never stale */
  double u, lo=0., hi=0.5; int i;
  if (w <= 0.) return 0.;
  if (fabs(w-1./3.) < 1e-14) return 1./3.;           /* before formation: the bath */
  if (w < 1e-4) u = 2.*w - 10.*w*w/3.;
  else { for(i=0;i<100;i++){ u=0.5*(lo+hi); if(tc_w_of_u(u)<w) lo=u; else hi=u; } u=0.5*(lo+hi); }
  return u/(1.-u);
}
"""

s = bg.read_text()
assert 'tc_plate' not in s, 'already patched: re-run the git clone cell first'
m = re.search(r'int\s+background_w_fld\s*\((.*?)\)\s*\{', s, re.S)
assert m, 'background_w_fld definition not found'
names = [re.split(r'[\s\*]+', p.strip())[-1] for p in m.group(1).split(',')]
print('background_w_fld arguments:', names)
assert len(names) == 5, names
pba, a, w, dw, integ = names
hook = (f"\n  if ({pba}->wa_fld > 999.) {{ double tc_cs2_;\n"
        f"    tc_plate({a}, -({pba}->wa_fld-1000.), {w}, {dw}, {integ}, &tc_cs2_);\n"
        f"    return _SUCCESS_; }}\n")
s = s[:m.start()] + PLATE_C + s[m.start():m.end()] + hook + s[m.end():]
bg.write_text(s)

h = hdr.read_text()
h = h.replace('#endif', 'double tc_cs2_of_w(double w);\n#endif', 1) if 'tc_cs2_of_w' not in h else h
hdr.write_text(h)

p = pt.read_text()
lines = p.split('\n'); hits = [i for i, l in enumerate(lines) if 'pba->cs2_fld' in l]
print(f'{len(hits)} uses of pba->cs2_fld in perturbations.c')
for i in hits:
    ctx = '\n'.join(lines[max(0, i-60):i])
    print(f'  line {i+1}:', lines[i].strip()[:110])
p = p.replace('pba->cs2_fld', '((pba->wa_fld > 999.) ? tc_cs2_of_w(w_fld) : pba->cs2_fld)')
print('cs2 now computed from w_fld at every use; if the build fails with "w_fld undeclared", send me the build log lines.')
pt.write_text(p)
print('patched.')''')

code("""%%bash
set -e
cd /content/class_public
make -j4 libclass.a > build.log 2>&1 || (tail -40 build.log; exit 1)
pip uninstall -y classy > /dev/null
pip install . > pip.log 2>&1 || (cd python && pip install . > ../pip2.log 2>&1) || (tail -40 pip.log; exit 1)
python -c "import classy, sys; print('patched classy at', classy.__file__)"
echo 'Now restart the session (Runtime > Restart session), then run the cells below.'""")

md("## After restarting: check the patch")

code(r'''import numpy as np, json, time
from classy import Class
LOG10AF_PHYS = -15.55                 # z_f = 3.6e15 (Paper I, Section 6)
# Planck 2018 best fit (CLASS's base_2018_plikHM_TTTEEE_lowl_lowE_lensing.ini), one 0.06 eV neutrino
NU = dict(N_ur=2.046, N_ncdm=1, m_ncdm=0.06, T_ncdm=0.7137658555036082)
OMC18 = 0.1201075
base = dict(output='tCl,pCl,lCl,mTk', lensing='yes', l_max_scalars=2508, P_k_max_1_Mpc=5.,
            gauge='newtonian', non_linear='none', **NU,
            omega_b=0.02238280, H0=67.32117, A_s=2.100549e-09, n_s=0.9660499,
            tau_reio=0.05430842, YHe=0.2454006)
def lcdm(**kw):
    c = Class(); c.set({**base, 'omega_cdm':OMC18, **kw}); c.compute(); return c
def plate(log10af, omega_plate=OMC18, **kw):
    h = kw.get('H0', base['H0'])/100.
    c = Class(); c.set({**base, 'omega_cdm':0., 'Omega_fld':omega_plate/h**2, 'use_ppf':'no',
                        'fluid_equation_of_state':'CLP', 'w0_fld':0., 'cs2_fld':1.,
                        'wa_fld':1000.-log10af, **kw}); c.compute(); return c

L = lcdm(); P = plate(LOG10AF_PHYS)
bgP = P.get_background()
z = bgP['z']; wcol = [k for k in bgP if 'w_fld' in k][0]
for zz in [1e4, 1089., 0.]:
    i = np.argmin(abs(z-zz)); print(f'z={zz:g}: w_fld = {bgP[wcol][i]:.3e}  (patched plate expects ~5e-48 (1+z)^3)')
print('Omega_Lambda (closure) =', P.Omega_Lambda() if hasattr(P,'Omega_Lambda') else 'n/a')

def maxdiff(A, B, key, lmin=2, lmax=2500):
    a, b = A.lensed_cl(2508)[key][lmin:lmax], B.lensed_cl(2508)[key][lmin:lmax]
    return np.max(np.abs(b/a - 1)) if key != 'te' else np.max(np.abs(b-a))/np.max(np.abs(a))
def mtransfer(C, comp):
    t = C.get_transfer(0.); k = t['k (h/Mpc)']
    om = C.get_background(); rb = om['(.)rho_b'][-1]; rc = om[comp][-1]
    dname = 'd_cdm' if 'cdm' in comp else 'd_fld'
    return k, (rb*t['d_b'] + rc*t[dname])/(rb+rc)
kL, dL = mtransfer(L, '(.)rho_cdm'); kP, dP = mtransfer(P, '(.)rho_fld')
sel = (kL > 1e-3) & (kL < 10.)
check = {k: float(maxdiff(L, P, k)) for k in ['tt','ee','te','pp']}
check['Pk_k<10'] = float(np.max(np.abs((np.interp(kL[sel], kP, dP)/dL[sel])**2 - 1)))
print('physical plate vs LCDM, largest fractional difference:', check)
print('expect ~1e-3 or below (Paper I: TT 3.4e-4, P(k) 1.2e-4 with w = cs2 = 0)')
# where in l do they differ?
cl0, cl1 = L.lensed_cl(2508), P.lensed_cl(2508)
bins = [(2,30),(30,200),(200,800),(800,1500),(1500,2500)]
check['tt_by_l'] = {f'{a}-{b}': float(np.max(np.abs(cl1['tt'][a:b]/cl0['tt'][a:b]-1))) for a,b in bins}
check['ee_by_l'] = {f'{a}-{b}': float(np.max(np.abs(cl1['ee'][a:b]/cl0['ee'][a:b]-1))) for a,b in bins}
print('TT by l:', check['tt_by_l']); print('EE by l:', check['ee_by_l'])
# same comparison with the LCDM run's CDM replaced by a plain constant-w fluid (w=0, cs2=0): isolates CLASS's fld machinery
try:
    h = base['H0']/100.; Q = Class()
    Q.set({**base, 'omega_cdm':0., 'Omega_fld':OMC18/h**2, 'use_ppf':'no', 'fluid_equation_of_state':'CLP',
           'w0_fld':0., 'wa_fld':0., 'cs2_fld':0.}); Q.compute()
    check['plain_fluid_vs_lcdm'] = {k: float(maxdiff(L, Q, k)) for k in ['tt','ee','pp']}
    check['plate_vs_plain_fluid'] = {k: float(maxdiff(Q, P, k)) for k in ['tt','ee','pp']}
    print('plain w=0 fluid vs LCDM:', check['plain_fluid_vs_lcdm'])
    print('plate vs plain w=0 fluid:', check['plate_vs_plain_fluid'], ' <- the patch itself; should be tiny')
except Exception as e:
    check['plain_fluid_error'] = str(e)[:300]; print('plain-fluid run failed:', e)''')

code(r'''# How the spectra move as formation is pushed later (w0 = a_f^3/4)
scan = {}
for l10 in [-10, -8, -7, -6, -5.5, -5, -4.5]:
    t0 = time.time()
    try:
        Pp = plate(l10)
        scan[l10] = {k: float(maxdiff(L, Pp, k)) for k in ['tt','ee','pp']}
        print(f'log10 a_f = {l10:5.1f}  w0 = {10**(3*l10)/4:.1e}  ' +
              '  '.join(f'{k}:{v:.1e}' for k,v in scan[l10].items()) + f'   ({time.time()-t0:.1f}s)')
    except Exception as e:
        scan[l10] = {'error': str(e)[:300]}; print(l10, 'ERROR', e)''')

md("## Likelihoods")

code(r'''import cobaya, os
from cobaya.install import install
PKG = '/content/cobaya_packages'; os.makedirs(PKG, exist_ok=True)
want = {
  'lowlTT':  ['planck_2018_lowl.TT'],
  'lowlEE':  ['planck_2018_lowl.EE_sroll2', 'planck_2018_lowl.EE'],
  'highl':   ['planck_2018_highl_plik.TTTEEE_lite_native'],
  'lensing': ['planck_2018_lensing.native'],
  'bao':     ['bao.desi_dr2', 'bao.desi_dr2.desi_bao_all', 'bao.desi_2024_bao_all'],
}
LIKES = {}
for role, names in want.items():
    for n in names:
        try:
            install({'likelihood': {n: None}}, path=PKG, no_progress_bars=True)
            LIKES[role] = n; break
        except Exception as e:
            print(f'  {n}: {str(e)[:120]}')
print('using:', LIKES)
TAU_PRIOR = 'lowlEE' not in LIKES     # fall back to a Gaussian tau prior if no low-l EE''')

code(r'''from cobaya.run import run
QUICK = False                       # True: LCDM, physical TC, and 3 profile points only
EXTRA = dict(gauge='newtonian', non_linear='none', l_max_scalars=2508,
             N_ur=2.046, N_ncdm=1, m_ncdm=0.06, T_ncdm=0.7137658555036082)   # Planck baseline neutrinos
common = {
  'logA':     {'prior': {'min': 2.5, 'max': 3.5}, 'ref': 3.044, 'proposal': 0.01, 'drop': True, 'latex': r'\log(10^{10}A_s)'},
  'A_s':      {'value': 'lambda logA: 1e-10*np.exp(logA)'},
  'n_s':      {'prior': {'min': 0.9, 'max': 1.03}, 'ref': 0.965, 'proposal': 0.004},
  'H0':       {'prior': {'min': 60, 'max': 80}, 'ref': 67.5, 'proposal': 0.5},
  'omega_b':  {'prior': {'min': 0.019, 'max': 0.025}, 'ref': 0.0224, 'proposal': 0.0001},
  'tau_reio': {'prior': {'min': 0.01, 'max': 0.2}, 'ref': 0.055, 'proposal': 0.006},
}
def info_for(model, log10af=None):
    params = dict(common)
    if model == 'lcdm':
        params['omega_cdm'] = {'prior': {'min': 0.10, 'max': 0.14}, 'ref': 0.120, 'proposal': 0.001}
        extra = dict(EXTRA)
    else:
        params['omega_plate'] = {'prior': {'min': 0.10, 'max': 0.14}, 'ref': 0.120, 'proposal': 0.001, 'drop': True}
        params['Omega_fld'] = {'value': 'lambda omega_plate, H0: omega_plate/(H0/100)**2'}
        if log10af is None:
            params['log10_af'] = {'prior': {'min': -16., 'max': -4.}, 'ref': -12., 'proposal': 0.5, 'drop': True}
            params['wa_fld'] = {'value': 'lambda log10_af: 1000. - log10_af'}
            extra = dict(EXTRA)
        else:
            extra = dict(EXTRA, wa_fld=1000. - log10af)
        extra.update(omega_cdm=0., use_ppf='no', fluid_equation_of_state='CLP', w0_fld=0., cs2_fld=1.)
    like = {LIKES[r]: None for r in LIKES}
    if TAU_PRIOR:
        like['tau_prior'] = {'external': 'lambda tau_reio: -0.5*((tau_reio-0.0544)/0.0073)**2'}
    return {'theory': {'classy': {'path': 'global', 'extra_args': extra}},
            'likelihood': like, 'params': params, 'packages_path': PKG,
            'sampler': {'minimize': {'method': 'bobyqa', 'best_of': 1, 'max_evals': 3000}},
            'force': True, 'output': f'/content/chains/{model}_{log10af}'}

import traceback
def best(model, log10af=None):
    t0 = time.time()
    try:
        upd, sampler = run(info_for(model, log10af))
    except Exception as e:
        tb = traceback.format_exc(); print(tb[-1500:])
        return {'error': tb[-1500:]}
    mn = sampler.products()['minimum']
    out = {k: float(mn[k]) for k in mn.index if k.startswith('chi2') or k in
           ('n_s','H0','omega_b','omega_cdm','omega_plate','tau_reio','logA','log10_af')}
    out['minutes'] = round((time.time()-t0)/60, 1)
    print(model, log10af, {k: round(v,3) for k,v in out.items() if k=='chi2' or k in ('H0','minutes','log10_af')})
    return out''')

code(r'''RES = {'class_check': check, 'scan': {str(k): v for k,v in scan.items()}, 'likelihoods': LIKES, 'tau_prior': TAU_PRIOR}
RES['lcdm'] = best('lcdm'); json.dump(RES, open('/content/paper1_results.json','w'), indent=1)
RES['tc_physical'] = best('tc', LOG10AF_PHYS); json.dump(RES, open('/content/paper1_results.json','w'), indent=1)
if 'chi2' in RES['lcdm'] and 'chi2' in RES['tc_physical']:
    print('Delta chi2 (TC physical - LCDM) =', RES['tc_physical']['chi2'] - RES['lcdm']['chi2'])''')

code(r'''grid = [-7., -5.5, -4.5] if QUICK else [-9., -7., -6., -5.5, -5., -4.75, -4.5]
RES['profile'] = {}
for l10 in grid:
    RES['profile'][str(l10)] = best('tc', l10)
    json.dump(RES, open('/content/paper1_results.json','w'), indent=1)
if not QUICK:
    RES['tc_free'] = best('tc')
json.dump(RES, open('/content/paper1_results.json','w'), indent=1)''')

code(r'''import matplotlib.pyplot as plt
c0 = RES['tc_physical'].get('chi2', np.nan)
ok = [k for k in RES['profile'] if 'chi2' in RES['profile'][k]]
xs = np.array([float(k) for k in ok]); ys = np.array([RES['profile'][k]['chi2'] - c0 for k in ok])
o = np.argsort(xs); xs, ys = xs[o], ys[o]
# 95% bound: first crossing of Delta chi2 = 4 above the physical value
lim = None
for i in range(1, len(xs)):
    if ys[i-1] < 4 <= ys[i]:
        lim = xs[i-1] + (4-ys[i-1])*(xs[i]-xs[i-1])/(ys[i]-ys[i-1]); break
RES['bound_log10_af_95'] = lim
RES['bound_w0_95'] = None if lim is None else 10**(3*lim)/4
print('95% bound: log10 a_f <', lim, '  w0 <', RES['bound_w0_95'])
plt.figure(figsize=(6,4))
plt.plot(xs, ys, 'o-'); plt.axhline(4, ls='--', c='gray')
plt.axvline(np.log10(6.4e-8), ls=':', c='C1', label='small-scale bound (Paper I)')
plt.axvline(np.log10(8e-5), ls=':', c='C2', label='BAO-only bound (Paper I)')
plt.xlabel('log10 a_f'); plt.ylabel('Δχ² vs physical plate'); plt.legend(); plt.tight_layout()
plt.savefig('/content/paper1_profile.png', dpi=150)
json.dump(RES, open('/content/paper1_results.json','w'), indent=1)
from google.colab import files
print(open('/content/paper1_results.json').read())   # copy this if the download is blocked
files.download('/content/paper1_results.json')''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(WORK+'/p1obj/Paper1_Planck_fit_v3.ipynb', 'w'), indent=1)
print('written', len(cells), 'cells')
