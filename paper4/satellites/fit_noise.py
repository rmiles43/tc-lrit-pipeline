"""TC-LRIT II Section 10 and Appendix C, referee point A2: a physical noise model in place of the flat 22% error floor.
The same model is applied to TC (P12 survivors) and Lambda-CDM; slope 2.4, population M*/L, main-body photometry.

Components (environment switches):
  EST = jeans | wolf | ap1 | ap2 | ap3 | apinf | apgal (per-galaxy apertures from env APGAL)
                         (apN: projected dispersion inside N half-light radii; apinf reproduces jeans)
                        predicted dispersion from the isotropic Jeans equation (as before) or from the mass inside the
                       3D half-light radius r_1/2 = 4/3 R_e, sigma^2 = G M(<r_1/2) / (3 r_1/2) (Wolf et al. 2010), which is
                       insensitive to the velocity anisotropy.
  BIN  = fit | 0       unresolved binary stars: sigma_obs^2 = sigma_pred^2 + sigma_b^2 with one global sigma_b (km/s) fitted
                       in 0-4 km/s, or none. Binaries add an absolute velocity, so they matter most at low dispersion.
  CUT  = pace | none   tidal disequilibrium, decided before the fit: drop the satellites that Pace, Erkal & Li (2022) predict
                       to be tidally disrupting from their density against the Milky Way's at pericentre
                       (Antlia II, Bootes III, Crater II; Grus II and Tucana III are not in the sample).
  SCAT = free | elves  scatter of log M* at fixed halo mass: fitted (constant), or fixed to the ELVES growing-scatter model
                       at slope 2.39 (Danieli et al. 2023): sigma(M) = 0.02 + 0.47 (11.894 - log M) for log M < 11.894,
                       with a galaxy-occupation floor at log M = MMIN (default 8.0).
Halo mass at fixed M*: p(m | M*) ∝ M^-0.9 (halo mass function per ln M) x N(log M*; log A + 2.4 (m - 10), sigma(m)) / sigma(m),
integrated on log M = 3-16 in steps of 0.01 (trapezoid); with constant sigma this reproduces the closed form of fit_scatter.py.
  FLOOR = fit | 0      diagnostic only: a fractional floor f on each measured error, fitted on top (Gaussian normalisation included).
  SBFIX = <km/s>       fix sigma_b (to compare both models at one shared binary dispersion).
  ROT  = <ln B>        rotation support of the isolated dwarfs, as for NGC 147: sigma_eff^2 = sigma^2 + k v_rot^2 (ROTK = k,
                       default 1/3), applied where Wheeler et al. (2017) find rotation favoured with ln B_rot > ROT
                       (0 = off; 1 = at least weak; 3 = at least moderate). v_rot from their Table 1; errors propagated.
  ROTALL = 1           apply the same rule to the satellites as well (default: isolated dwarfs only).
  EXCL = name,...      drop named galaxies (sensitivity only).
Usage: EST=wolf BIN=fit CUT=pace SCAT=free python3 fit_noise.py
"""
import os, sys, time, numpy as np
from scipy.optimize import minimize
from scipy.integrate import simpson
HERE = os.path.dirname(os.path.abspath(__file__))
EST = os.environ.get('EST', 'wolf'); BIN = os.environ.get('BIN', 'fit'); CUT = os.environ.get('CUT', 'pace')
SCAT = os.environ.get('SCAT', 'free'); MMIN = float(os.environ.get('MMIN', '8.0'))
FLOOR = os.environ.get('FLOOR', '0'); SBFIX = os.environ.get('SBFIX', '')
ROT = float(os.environ.get('ROT', '0')); ROTK = float(os.environ.get('ROTK', '0.3333333'))
EXCL = [x for x in os.environ.get('EXCL', '').split(',') if x]
os.environ['STRIP'] = 'NONE'; os.environ['PERI'] = '1.0'
s = open(os.path.join(HERE, 'fit_scatter.py')).read(); s = s[:s.index('MGF = np.linspace')]
exec(s)                      # GAL, NS, MG, P (Jeans tables), S, EM, EP, LOGUL, predict, UL, J, ...
ALPHA = float(os.environ.get('ALPHA', '2.39' if SCAT == 'elves' else '2.4'))   # ELVES growing-scatter model: slope 2.39

def pred_wolf(n, h, d, L, Re, Mp, mode):
    U = UL.get(n, 2.0); Mst = U*L; c = cDM(Mp)
    rt = 10.0
    for _ in range(30): rt = d*(nfw_M(rt, Mp, c)/(3*host_M(d, h)))**(1/3)
    r = np.logspace(-3, 3, 4000)*Re; x = r/Re
    Mr = Mst*x**3/(1+x**2)**1.5; gN = G*Mr*Ms/(r*kpc)**2; Md = nfw_M(np.minimum(r, rt), Mp, c)*core_factor(np.minimum(r, rt), Mp, c, Mst, Re, n, mode)
    if mode == 'LCDM': g = gN + G*Md*Ms/(r*kpc)**2
    else:
        gT = J.g_own(gN); Mph = (gT-gN)*(r*kpc)**2/(G*Ms)
        f = max(0.0, 1-np.interp(rt, r, Mph)/nfw_M(rt, Mp, c)); g = gT + G*f*Md*Ms/(r*kpc)**2
    r12 = 4/3*Re
    return np.sqrt(np.interp(r12, r, g)*r12*kpc/3)/1e3

def pred_ap(n, h, d, L, Re, Mp, mode, apers=(1.0, 2.0, 3.0, 1e6)):
    """Projected, luminosity-weighted line-of-sight dispersion inside apertures R_ap = a x R_e (isotropic Jeans):
    sigma_ap^2 = int P(r) r^2 w(r) dr / int rho(r) r^2 w(r) dr, w = 1 for r < R_ap, 1 - sqrt(1 - R_ap^2/r^2) outside."""
    U = UL.get(n, 2.0); Mst = U*L; c = cDM(Mp)
    rt = 10.0
    for _ in range(30): rt = d*(nfw_M(rt, Mp, c)/(3*host_M(d, h)))**(1/3)
    x = np.logspace(-3, 3, 4000); r = x*Re; rho = (1+x**2)**-2.5
    Mr = Mst*x**3/(1+x**2)**1.5; gN = G*Mr*Ms/(r*kpc)**2; Md = nfw_M(np.minimum(r, rt), Mp, c)*core_factor(np.minimum(r, rt), Mp, c, Mst, Re, n, mode)
    if mode == 'LCDM': g = gN + G*Md*Ms/(r*kpc)**2
    else:
        gT = J.g_own(gN); Mph = (gT-gN)*(r*kpc)**2/(G*Ms)
        f = max(0.0, 1-np.interp(rt, r, Mph)/nfw_M(rt, Mp, c)); g = gT + G*f*Md*Ms/(r*kpc)**2
    Pp = ctz((rho*g)[::-1], -(r*kpc)[::-1], initial=0)[::-1]
    out = []
    for a in apers:
        w = np.where(x < a, 1.0, 1 - np.sqrt(np.clip(1 - (a/x)**2, 0, 1)))
        out.append(np.sqrt(np.trapezoid(Pp*r**2*w, r)/np.trapezoid(rho*r**2*w, r))/1e3)
    return out
from scipy.integrate import cumulative_trapezoid as ctz
sys.path.insert(0, HERE); from cores import core_factor, CORE, CORETC
if EST.startswith('ap'):
    tf = os.path.join(HERE, 'fit_noise_tab_ap.npz' if CORE == 'none' else f'fit_noise_tab_ap_{CORE}{"_tc" if CORETC else ""}.npz')
    if os.path.exists(tf):
        T = np.load(tf)
    elif CORE != 'none':
        # cores change only the dwarfs' inner profile: tabulate where the halo-mass weights live (log M = 7.9-12.6)
        # and keep the cuspy values outside, where every weight is negligible
        t0 = time.time(); T = dict(np.load(os.path.join(HERE, 'fit_noise_tab_ap.npz'))); sel = np.where((MG >= 7.9) & (MG <= 12.6))[0]
        for m in (('surv', 'LCDM') if CORETC else ('LCDM',)):
            arr = np.array([[pred_ap(n, h, d, L, Re, 10**MG[j], m) for j in sel] for n, h, d, L, Re, s_, em, ep in GAL])
            for k, lab in enumerate(('ap1', 'ap2', 'ap3', 'apinf')): T[f'{m}_{lab}'][:, sel] = arr[:, :, k]
        np.savez(tf, **T); print(f"cored aperture tables ({CORE}) in {time.time()-t0:.0f} s")
    else:
        t0 = time.time(); T = {}
        for m in ('surv', 'LCDM'):
            arr = np.array([[pred_ap(n, h, d, L, Re, 10**mm, m) for mm in MG] for n, h, d, L, Re, s_, em, ep in GAL])
            for k, lab in enumerate(('ap1', 'ap2', 'ap3', 'apinf')): T[f'{m}_{lab}'] = arr[:, :, k]
        np.savez(tf, **T); print(f"aperture tables in {time.time()-t0:.0f} s")
    if EST == 'apgal':
        # per-galaxy apertures APGAL="name:a;name:a" (in R_e); every other galaxy keeps the whole-galaxy value
        P = {m: T[f'{m}_apinf'].copy() for m in ('surv', 'LCDM')}
        for item in os.environ.get('APGAL', '').split(';'):
            if not item: continue
            nm, a = item.rsplit(':', 1); i = [g[0] for g in GAL].index(nm); n, h, d, L, Re, s_, em, ep = GAL[i]
            for m in P: P[m][i] = [pred_ap(n, h, d, L, Re, 10**mm, m, apers=(float(a),))[0] for mm in MG]
            print(f"   aperture: {nm} at {float(a):.2f} R_e")
    else:
        P = {m: T[f'{m}_{EST}'] for m in ('surv', 'LCDM')}
    if CORE != 'none': print(f"   cores: CORE={CORE} CORETC={CORETC}")
if EST == 'wolf':
    tf = os.path.join(HERE, 'fit_noise_tab_wolf.npz' if CORE == 'none' else f'fit_noise_tab_wolf_{CORE}{"_tc" if CORETC else ""}.npz')
    if os.path.exists(tf):
        T = np.load(tf); P = {'surv': T['surv'], 'LCDM': T['LCDM']}
    elif CORE != 'none':
        # cores: recompute where the halo-mass weights live (log M = 7.9-12.6), keep the cuspy table outside
        t0 = time.time(); T0 = np.load(os.path.join(HERE, 'fit_noise_tab_wolf.npz')); P = {'surv': T0['surv'].copy(), 'LCDM': T0['LCDM'].copy()}
        sel = np.where((MG >= 7.9) & (MG <= 12.6))[0]
        for m in (('surv', 'LCDM') if CORETC else ('LCDM',)):
            P[m][:, sel] = np.array([[pred_wolf(n, h, d, L, Re, 10**MG[j], m) for j in sel] for n, h, d, L, Re, s_, em, ep in GAL])
        np.savez(tf, **P); print(f"cored Wolf tables ({CORE}) in {time.time()-t0:.0f} s")
    else:
        t0 = time.time()
        P = {m: np.array([[pred_wolf(n, h, d, L, Re, 10**mm, m) for mm in MG] for n, h, d, L, Re, s_, em, ep in GAL]) for m in ('surv', 'LCDM')}
        np.savez(tf, **P); print(f"Wolf tables in {time.time()-t0:.0f} s")

# Wheeler et al. 2017, Table 1: v_rot (km/s, +err, -err) and ln B_rot for the isolated dwarfs
WROT = {'NGC 6822': (9.38, 2.77, 3.46, 3.30), 'IC 1613': (4.99, 3.96, 6.57, 1.46), 'VV 124': (5.22, 8.98, 5.25, -0.47),
        'Pegasus dIrr': (16.25, 2.56, 2.24, 29.09), 'Leo A': (10.93, 5.17, 4.85, 1.50), 'Cetus': (0.15, 2.75, 4.65, -1.46),
        'Aquarius': (10.47, 5.68, 5.66, 0.62), 'Leo T': (0.66, 8.20, 7.13, -0.64), 'Tucana': (4.79, 8.99, 8.64, -0.25),
        # satellites with ln B_rot > 1 in the same table (ROTALL=1); the others have ln B_rot < 1 and are unchanged
        'Canes Venatici II': (5.21, 1.83, 1.91, 1.64), 'Draco': (2.62, 0.90, 0.86, 1.99), 'Andromeda II': (11.43, 1.31, 1.33, 70.13),
        'Andromeda VII': (6.11, 2.65, 2.59, 1.25), 'NGC 147': (17.05, 1.81, 1.91, 77.56), 'NGC 185': (10.62, 2.87, 2.48, 12.99)}
ROTALL = int(os.environ.get('ROTALL', '0'))
if ROT > 0:
    S0, EM0_, EP0_ = S.copy(), EM.copy(), EP.copy()
    for i in range(0 if ROTALL else NS, len(GAL)):
        n = GAL[i][0]
        if n in WROT and WROT[n][3] > ROT:
            v, vp, vm, _ = WROT[n]; se = np.sqrt(S0[i]**2 + ROTK*v**2)
            S[i] = se; EM[i] = np.sqrt((S0[i]*EM0_[i])**2 + (ROTK*v*vm)**2)/se; EP[i] = np.sqrt((S0[i]*EP0_[i])**2 + (ROTK*v*vp)**2)/se
            print(f"   rotation: {n} sigma {S0[i]:.1f} -> {se:.2f} (-{EM[i]:.2f}/+{EP[i]:.2f})")
TIDAL = {'Antlia II', 'Bootes III', 'Crater II'}
KEEP = np.array([not (CUT == 'pace' and g[0] in TIDAL) and g[0] not in EXCL for g in GAL]); NSK = KEEP[:NS].sum()
FAINT = np.array([False]*NS + [g[3] < 1e6 for g in FLD])

def sig_of_m(m, sg):
    if SCAT == 'elves': return 0.02 + 0.47*np.clip(11.894 - m, 0, None)
    return np.full_like(m, sg)
def weights(logA, sg):
    """p(m | M*) on MG for every galaxy (rows), normalised."""
    sm = sig_of_m(MG, sg)
    if SCAT != 'elves' and sg <= 0: return None
    mu = np.log10(10**logA) + ALPHA*(MG - 10)                       # mean log M* at halo mass m
    w = 10**(-0.9*MG)[None, :] * np.exp(-0.5*((LOGUL[:, None] - mu[None, :])/sm[None, :])**2) / sm[None, :]
    if SCAT == 'elves': w = w * (MG >= MMIN)[None, :]
    return w / np.trapezoid(w, MG, axis=1)[:, None]
FL = [0.0]
SCATINT = os.environ.get('SCATINT', 'obs')   # intrinsic scatter FL[0]: 'obs' = fractional floor on the observed dispersion,
                                             # 'pred' = fractional scatter about the predicted dispersion (generative)
def lk_table(mode, sb):
    po = np.sqrt(P[mode]**2 + sb**2); f = FL[0]
    if SCATINT == 'pred':
        em = np.sqrt(EM[:, None]**2 + (f*po)**2); ep = np.sqrt(EP[:, None]**2 + (f*po)**2)
        return np.exp(-0.5*((po - S[:, None])/np.where(po > S[:, None], ep, em))**2) * np.sqrt(EM*EP)[:, None]/np.sqrt(em*ep)
    em = np.sqrt(EM**2 + (f*S)**2); ep = np.sqrt(EP**2 + (f*S)**2)
    return np.exp(-0.5*((po - S[:, None])/np.where(po > S[:, None], ep[:, None], em[:, None]))**2) * (np.sqrt(EM*EP)/np.sqrt(em*ep))[:, None]
def m2lnL_each(mode, logA, sg, sb, method='trap'):
    lk = lk_table(mode, sb); w = weights(logA, sg)
    if w is None:
        m0 = 10 + (LOGUL - logA)/ALPHA
        like = np.array([np.interp(m0[i], MG, lk[i]) for i in range(len(GAL))])
    else:
        like = np.trapezoid(w*lk, MG, axis=1) if method == 'trap' else simpson(w*lk, x=MG, axis=1)
    return -2*np.log(np.maximum(like, 1e-300))
def tot(mode, logA, sg, sb, method='trap'): return m2lnL_each(mode, logA, sg, sb, method)[KEEP].sum()

def fit(mode):
    if FLOOR == 'fit':
        best = None
        for f in np.arange(0, 0.301, 0.05):
            FL[0] = f; r = fit1(mode)
            if best is None or r[0] < best[0][0]: best = (r, f)
        FL[0] = best[1]; return best[0]
    return fit1(mode)
def fit1(mode):
    sbs = ([float(SBFIX)] if SBFIX else np.arange(0, 4.01, 0.25)) if BIN == 'fit' else [0.0]
    sgs = [None] if SCAT == 'elves' else np.arange(0.0, 2.41, 0.1)
    best = (np.inf,)
    for sb in sbs:
        for sg in sgs:
            sgv = 0.0 if sg is None else sg
            r = minimize(lambda x: tot(mode, x[0], sgv, sb), [7.0 if sgv < 1 else 6.0], method='Nelder-Mead', options={'xatol': 1e-3})
            if r.fun < best[0]: best = (r.fun, r.x[0], sgv, sb)
    free = [0] + ([1] if SCAT != 'elves' else []) + ([2] if BIN == 'fit' and not SBFIX else [])
    def f(x):
        p = list(best[1:]);
        for k, i in enumerate(free): p[i] = abs(x[k]) if i else x[k]
        if BIN == 'fit' and p[2] > 6: return 1e9
        return tot(mode, p[0], p[1], p[2])
    r = minimize(f, [best[1+i] for i in free], method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-4, 'maxiter': 4000})
    p = list(best[1:])
    for k, i in enumerate(free): p[i] = abs(r.x[k]) if i else r.x[k]
    return r.fun, p, best

print(f"EST={EST} BIN={BIN} CUT={CUT} SCAT={SCAT} ALPHA={ALPHA} ROT={ROT} ROTK={ROTK:.3f} EXCL={EXCL}{' MMIN='+str(MMIN) if SCAT=='elves' else ''}: {NSK} satellites + {len(GAL)-NS} isolated dwarfs")
R = {}
for mode, lab in (('surv', 'TC'), ('LCDM', 'LCDM')):
    v, p, g = fit(mode); R[mode] = (v, p)
    e = m2lnL_each(mode, *p); simp = tot(mode, *p, method='simp')
    if FLOOR == 'fit': print(f"   floor fitted: {FL[0]:.3f}")
    print(f"{lab:5s}: -2lnL {v:.2f} (grid {g[0]:.2f}; Simpson {simp:.2f}) at log A {p[0]:.3f}, sigma {('ELVES' if SCAT=='elves' else f'{p[1]:.3f}')}, sigma_b {p[2]:.2f} km/s"
          f" | satellites {e[:NS][KEEP[:NS]].sum():.1f}, isolated {e[NS:][KEEP[NS:]].sum():.1f}, faint isolated {e[FAINT & KEEP].sum():.1f}")
k = 1 + (SCAT != 'elves') + (BIN == 'fit' and not SBFIX) + (FLOOR == 'fit'); n = KEEP.sum(); d = R['LCDM'][0] - R['surv'][0]
print(f"LCDM - TC = {d:+.2f} ({k} parameters each, n = {n}); with P12 as an extra TC parameter: dAIC {d-2:+.2f}, dBIC {d-np.log(n):+.2f} (positive favours TC)")
