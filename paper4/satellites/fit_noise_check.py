"""Second-method check of fit_noise.py at its optimum: no table, no trapezoid. For each galaxy the halo-mass distribution
p(m | M*) is built on its own grid (step 0.002 dex, from MMIN), 1000 halo masses are taken at its quantiles, and predict()
is called directly; the likelihood is the mean of exp(-pull^2/2) with sigma_obs^2 = sigma_pred^2 + sigma_b^2.
Env ROT, ROTK, EXCL as in fit_noise.py.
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
ROT = float(os.environ.get('ROT', '0')); ROTK = float(os.environ.get('ROTK', '0.3333333'))
EXCL = [x for x in os.environ.get('EXCL', '').split(',') if x]
WROT = {'NGC 6822': (9.38, 2.77, 3.46, 3.30), 'IC 1613': (4.99, 3.96, 6.57, 1.46), 'Pegasus dIrr': (16.25, 2.56, 2.24, 29.09),
        'Leo A': (10.93, 5.17, 4.85, 1.50), 'Aquarius': (10.47, 5.68, 5.66, 0.62),
        'Canes Venatici II': (5.21, 1.83, 1.91, 1.64), 'Draco': (2.62, 0.90, 0.86, 1.99), 'Andromeda II': (11.43, 1.31, 1.33, 70.13),
        'Andromeda VII': (6.11, 2.65, 2.59, 1.25), 'NGC 147': (17.05, 1.81, 1.91, 77.56), 'NGC 185': (10.62, 2.87, 2.48, 12.99)}
ROTALL = int(os.environ.get('ROTALL', '0')); ISO = set(g[0] for g in FLD)
FSC = float(os.environ.get('FSC', '0'))   # intrinsic scatter about the prediction
def obs(n, s_, em, ep):
    if ROT > 0 and n in WROT and WROT[n][3] > ROT and (ROTALL or n in ISO):
        v, vp, vm, _ = WROT[n]; se = np.sqrt(s_**2 + ROTK*v**2)
        return se, np.sqrt((s_*em)**2 + (ROTK*v*vm)**2)/se, np.sqrt((s_*ep)**2 + (ROTK*v*vp)**2)/se
    return s_, em, ep
APG = {}
for item in os.environ.get('APGAL', '').split(';'):
    if item: nm, a = item.rsplit(':', 1); APG[nm] = float(a)
from scipy.integrate import cumulative_trapezoid as ctz
sys.path.insert(0, HERE); from cores import core_factor, CORE, CORETC
def pred_ap_abel(n, h, d, L, Re, Mp, mode, a):
    # independent route: project Sigma sigma_los^2(R) = 2 int_0^inf P(sqrt(R^2+u^2)) du by direct quadrature, then
    # average over the aperture R < a R_e with weight 2 pi R Sigma(R)
    U = UL.get(n, 2.0); Mst = U*L; c = cDM(Mp); rt = 10.0
    for _ in range(30): rt = d*(nfw_M(rt, Mp, c)/(3*host_M(d, h)))**(1/3)
    x = np.logspace(-3, 3.3, 3000); r = x*Re; rho = (1+x**2)**-2.5
    Mr = Mst*x**3/(1+x**2)**1.5; gN = G*Mr*Ms/(r*kpc)**2; Md = nfw_M(np.minimum(r, rt), Mp, c)*core_factor(np.minimum(r, rt), Mp, c, Mst, Re, n, mode)
    if mode == 'LCDM': g = gN + G*Md*Ms/(r*kpc)**2
    else:
        gT = J.g_own(gN); Mph = (gT-gN)*(r*kpc)**2/(G*Ms)
        f = max(0.0, 1-np.interp(rt, r, Mph)/nfw_M(rt, Mp, c)); g = gT + G*f*Md*Ms/(r*kpc)**2
    Pp = ctz((rho*g)[::-1], -(r*kpc)[::-1], initial=0)[::-1]
    R = (np.linspace(1e-3, a, 120) if a <= 5 else np.geomspace(1e-3, a, 400))*Re; u = np.logspace(-4, 3.3, 2000)*Re
    rr = np.sqrt(R[:, None]**2 + u[None, :]**2)
    SP = 2*np.trapezoid(np.interp(rr, r, Pp), u, axis=1); SR = 2*np.trapezoid(np.interp(rr, r, rho), u, axis=1)
    return np.sqrt(np.trapezoid(R*SP, R)/np.trapezoid(R*SR, R))/1e3
mg = np.arange(MMIN, 14.0, 0.002); sig = 0.02 + 0.47*np.clip(11.894 - mg, 0, None)
q = (np.arange(1000) + 0.5)/1000
out = {}
for mode, la, sb in (('surv', args[0], args[1]), ('LCDM', args[2], args[3])):
    tot = 0.0
    for (n, h, d, L, Re, s_, em, ep) in GAL:
        if (CUT == 'pace' and n in TIDAL) or n in EXCL: continue
        s_, em, ep = obs(n, s_, em, ep)
        logMs = np.log10(UL.get(n, 2.0)*L)
        w = 10**(-0.9*mg)*np.exp(-0.5*((logMs - la - ALPHA*(mg - 10))/sig)**2)/sig
        cdf = np.cumsum(w); cdf /= cdf[-1]; ms = np.interp(q, cdf, mg)
        if CORE != 'none':      # cored halos: every galaxy through the Abel route (whole galaxy = 1000 R_e)
            a_ = APG[n] if (n in APG and APG[n] < 100) else 1000.0
            pr = np.sqrt(np.array([pred_ap_abel(n, h, d, L, Re, 10**m, mode, a_) for m in ms[::10]])**2 + sb**2)
        elif n in APG and APG[n] < 100:
            pr = np.sqrt(np.array([pred_ap_abel(n, h, d, L, Re, 10**m, mode, APG[n]) for m in ms[::10]])**2 + sb**2)
        else:
            pr = np.sqrt(np.array([predict(n, h, d, L, Re, 10**m, mode) for m in ms])**2 + sb**2)
        if FSC > 0:     # intrinsic scatter f about the prediction (SCATINT=pred), Gaussian normalisation included
            emp = np.sqrt(em**2 + (FSC*pr)**2); epp = np.sqrt(ep**2 + (FSC*pr)**2)
            pl = np.array([J.pull(p, s_, a_m, a_p) for p, a_m, a_p in zip(pr, emp, epp)])
            tot += -2*np.log(max(np.mean(np.exp(-0.5*pl**2)*np.sqrt(em*ep)/np.sqrt(emp*epp)), 1e-300))
        else:
            tot += -2*np.log(max(np.mean(np.exp(-0.5*np.array([J.pull(p, s_, em, ep) for p in pr])**2)), 1e-300))
    out[mode] = tot
    print(f"{mode}: -2lnL {tot:.2f} (log A {la}, sigma_b {sb})", flush=True)
print(f"LCDM - TC = {out['LCDM'] - out['surv']:+.2f}")
