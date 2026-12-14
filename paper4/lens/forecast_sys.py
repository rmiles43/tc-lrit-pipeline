"""Group-lensing forecast with observational systematics (TC-LRIT II Section 11, TC-LRIT IV Section 7; referee point
on miscentring, the two-halo term, photometric redshifts and Sigma_crit at z = 0.01-0.04).

Builds on forecast_zt.py (same profiles, group counts, shape noise and LSS covariance, switch at the group epoch 0.037) and
adds, for every model (TC truth and the refitted Lambda-CDM halo):
  * miscentring: a fraction f_mis of groups is centred off the mass centre by a Rayleigh offset of scale s_off;
      Sigma_mis(R) = int dR_s p(R_s) (1/pi) int_0^pi Sigma(sqrt(R^2 + R_s^2 + 2 R R_s cos t)) dt, and the observed
      DeltaSigma = (1 - f_mis) DeltaSigma_cen + f_mis DeltaSigma_mis (each computed from its own Sigma).
      Fiducial f_mis = 0.25, s_off = 0.15 r_200 (80 kpc); prior widths 0.10 and 40 kpc, or both free (pessimistic).
  * two-halo term: DeltaSigma_2h = A_2h b(M) rho_m int k dk/2pi P_lin(k) J_2(kR) (Tinker et al. 2010 bias at each
      model's mass); A_2h = 1 +/- 0.2 absorbs assembly bias and halo-model error. Checked against a direct projection
      of the linear correlation function.
  * Sigma_crit: averaged over a Smail source distribution (median z_s 0.7 current, 0.9 Stage IV) instead of one plane.
  * multiplicative bias m on DeltaSigma: shear calibration (0.02 current, 0.005 Stage IV) in quadrature with the
      photometric-redshift bias of the source mean (delta z = 0.02 current, 0.002 Stage IV), converted through
      d ln <Sigma_crit^-1> / d z_s at each lens redshift.
  * lens distances: peculiar velocities (300 km/s) change D_l by sigma_v/cz per group; the stack is forward-modelled
      as the average of x DeltaSigma(x R) over x ~ N(1, sigma_v/cz), for both models.
Significance = sqrt(min Delta chi^2) of Lambda-CDM (M_200 and every nuisance free, Gaussian priors added) against the
noise-free TC stack (TC itself at its fiducial nuisances). Second method: a Monte Carlo with the nuisances drawn from
their priors and the noise added, both models refitted with the nuisances linearised (generalised least squares).
Run from .work:  python3 lens/forecast_sys.py
"""
import numpy as np, sys, os
from scipy.optimize import minimize
from scipy.special import jv, spherical_jn
exec(open('lens/forecast_zt.py').read().split('if __name__ == "__main__":')[0])
from scipy.integrate import cumulative_trapezoid as ctz, simpson, quad

ZT = 0.037; f_gp = 0.3
# ---------- projection without differentiating M(r) ----------
# The TC wall is a step in M(r) (a shell). Differentiating M on the grid and log-interpolating the density along the line of
# sight does not conserve the shell's mass, and the result depends on the grid (checked in __main__). Here every quantity
# comes from the projected mass M_p(<R) = sum_i dM_i w(r_i, R), w = 1 (r < R), 1 - sqrt(1 - R^2/r^2) (r > R), a sum over the
# shells dM_i = diff(M) that is exact for a step, and DeltaSigma is averaged over each radial bin as measured (area weight):
#   <DeltaSigma>_bin = <M_p(<R)/(pi R^2)>_bin - [M_p(R2) - M_p(R1)] / [pi (R2^2 - R1^2)].
# Miscentring moves rings of the centred projected mass: a ring of radius a offset by s has the fraction
#   (pi - arccos(clip((R^2 - a^2 - s^2)/(2 a s), -1, 1)))/pi inside R about the new centre (mass-conserving).
NR3 = 20000; r3 = np.geomspace(1, 2e4, NR3)
RE = np.geomspace(5, 4000, 400)                     # evaluation grid for M_p(<R), kpc
RA = np.geomspace(0.5, 2e4, 1200)                   # ring grid
SG_ = np.linspace(0, 1400, 57)[1:]                  # offset grid, kpc
def Mproj(M, R):
    Mr = np.interp(r3, r, M); dM = np.diff(Mr); rm = np.sqrt(r3[1:]*r3[:-1])
    x = np.clip(R[:, None]/rm[None, :], 0, None)
    w = np.where(x >= 1, 1.0, 1 - np.sqrt(np.clip(1 - x**2, 0, 1)))
    return Mr[0] + w @ dM
_K = {}
def Kmis():
    if 'K' not in _K:
        a = np.sqrt(RA[1:]*RA[:-1])[:, None, None]; s_ = SG_[None, :, None]; R = RE[None, None, :]
        u = (R**2 - a**2 - s_**2)/(2*a*s_)
        _K['K'] = ((np.pi - np.arccos(np.clip(u, -1, 1)))/np.pi).reshape(len(RA) - 1, -1)
    return _K['K']
NSUB = 16
_sub = [np.geomspace(Rb[i], Rb[i+1], NSUB) for i in range(len(Rm))]
def binavg(Mfun):
    out = []
    for i, Rs_ in enumerate(_sub):
        A = np.pi*(Rb[i+1]**2 - Rb[i]**2)
        t1 = np.trapezoid(Mfun(Rs_)/(np.pi*Rs_**2)*2*np.pi*Rs_, Rs_)/A
        out.append(t1 - (Mfun(np.array([Rb[i+1]]))[0] - Mfun(np.array([Rb[i]]))[0])/A)
    return np.array(out)/1e6                        # Msun/pc^2
def interpM(Mgrid):
    lR = np.log(RE); return lambda R: np.interp(np.log(R), lR, Mgrid)
SOFF = np.array([20., 40., 60., 80., 110., 150., 200., 270.])   # kpc, Rayleigh scale
XPV = None
def components(M, sx=0.0):
    """bin-averaged DeltaSigma: centred, and miscentred for each Rayleigh scale on SOFF; optional lens-distance smearing
    x ~ N(1, sx) applied as M_p(<R) -> M_p(<xR)/x."""
    Mc = Mproj(M, RE); MA = Mproj(M, RA); dm = np.diff(MA)
    Ms_ = (dm @ Kmis()).reshape(len(SG_), len(RE))   # M_p(<R) about centres offset by s
    mis = []
    for so in SOFF:
        p = SG_/so**2*np.exp(-SG_**2/(2*so**2)); p /= np.trapezoid(np.concatenate([[0], p]), np.concatenate([[0], SG_]))
        dsg = np.gradient(SG_); mis.append((p*dsg) @ Ms_ / np.sum(p*dsg))
    def smear(Mg):
        if sx <= 0: return binavg(interpM(Mg))
        xs = np.linspace(-3, 3, 25); wx = np.exp(-xs**2/2); wx /= wx.sum(); f = interpM(Mg)
        return sum(w*binavg(lambda R, x=x: f(x*R)/x) for x, w in zip(1 + sx*xs, wx))
    return smear(Mc), np.array([smear(m) for m in mis])
# ---------- two-halo term ----------
kq = np.geomspace(1e-4, 200, 40000); Pq = Plin0(kq)
def DS2h_unit(z, R_kpc):
    """rho_m int k dk/2pi P(k) J2(kR), comoving->physical, Msun/pc^2 for b = 1."""
    Rc = R_kpc/1e3*(1+z); out = []
    for x in Rc: out.append(simpson(kq*Pq*D(z)**2*jv(2, kq*x), x=kq)/(2*np.pi))
    return rho_m*np.array(out)*(1+z)**2/1e12
def DS2h_check(z, R_kpc):
    """Independent: xi_lin(r) by direct quadrature, projected along the line of sight to +/-100 Mpc."""
    rr = np.geomspace(0.01, 300, 1500)
    xi = np.array([simpson(kq**2*Pq*D(z)**2*np.sinc(kq*x/np.pi)*np.exp(-(kq/50)**2), x=kq)/(2*np.pi**2) for x in rr])
    Rgg = np.geomspace(1e-3, 3, 300); pi_ = np.linspace(0, 100, 4001)
    S = np.array([2*np.trapezoid(np.interp(np.sqrt(R**2 + pi_**2), rr, xi), pi_) for R in Rgg])
    Sbar = (ctz(2*np.pi*Rgg*S, Rgg, initial=0) + np.pi*Rgg[0]**2*S[0])/(np.pi*Rgg**2)
    return rho_m*np.interp(R_kpc/1e3*(1+z), Rgg, Sbar - S)*(1+z)**2/1e12
def bias_T10(M200c, z):
    nu = 1.686/sigma_M(M200c*M200m_over_M200c, z); y = np.log10(200)
    A = 1 + 0.24*y*np.exp(-(4/y)**4); a = 0.44*y - 0.88; B = 0.183; b = 1.5; C = 0.019 + 0.107*y + 0.19*np.exp(-(4/y)**4); c = 2.4
    return 1 - A*nu**a/(nu**a + 1.686**a) + B*nu**b + C*nu**c

# ---------- Sigma_crit over a source distribution; photo-z sensitivity ----------
def nz(zs, zmed): z0 = zmed/1.412; return zs**2*np.exp(-(zs/z0)**1.5)
def Sc_inv_eff(zl, zmed, dz=0.0):
    zz = np.linspace(0.001, 4, 800); w = nz(zz, zmed); w /= np.trapezoid(w, zz)
    inv = np.array([1/Sigcrit(zl, z + dz) if z + dz > zl + 1e-3 else 0.0 for z in zz])
    return np.trapezoid(w*inv, zz)

def slice_model(zl, fbp, lMg, sx=0.0):
    P = profiles(zl, fbp, ZT); s = setup(zl, fbp=fbp)
    Ttc = components(P['_M'], sx)
    TL = []
    for lM in lMg:
        q = setup(zl, M200=10**lM, fbp=fbp*2e13/10**lM); TL.append(components(q['Mp'] + q['Mdm'], sx))
    u2h = DS2h_unit(zl, Rm)
    return dict(TC=Ttc, L=TL, MOND=components(mond(s['Mp']), sx), u2h=u2h, bTC=bias_T10(2e13, zl),
                bL=np.array([bias_T10(10**lM, zl) for lM in lMg]), r200=s['r200'], rw=P['rw'])
_prof = profiles
def profiles(zl, fbp, zT):
    s = setup(zl, fbp=fbp); rw = max(vf_kpc_Gyr*(age(zl) - age(zT)), 0.0)
    Mt = tc_wall(s['Mp'], s['Mdm'], rw)[0] if rw > 0 else s['Mp'] + s['Mdm']
    return dict(_M=Mt, rw=rw)

def build(sv, fbp, N, neff, zmed, sys_on=True, lss=True, boost=1.0, nsl=6, pv=True):
    edges = np.linspace(0.01, ZT, nsl + 1); zc = 0.5*(edges[1:] + edges[:-1])
    dV = np.array([quad(lambda z: Dc(z)**2/E(z), a, b)[0] for a, b in zip(edges[:-1], edges[1:])]); Nz = N*dV/dV.sum()
    lMg = np.linspace(12.6, 13.8, 25); SL = []
    for zl, n in zip(zc, Nz):
        m = slice_model(zl, fbp, lMg, (300.0/(c_kms*zl)) if (pv and sys_on) else 0.0)
        Sc_one = Sigcrit(zl, zmed); Sc_eff = 1/Sc_inv_eff(zl, zmed) if sys_on else Sc_one
        key = (round(zl, 5), zmed, boost)
        if key not in _cov: _cov[key] = cov_annuli(Rb/(DA(zl)*1e3), zmed, boost)
        sh = (sigma_bins(zl, 1.0, neff, zmed)*Sc_eff/Sc_one)**2
        C = (np.diag(sh) + (_cov[key]*Sc_eff**2 if lss else 0))/n
        dz = 0.02 if neff < 20 else 0.002
        mz = abs(np.log(Sc_inv_eff(zl, zmed, dz)/Sc_inv_eff(zl, zmed)))
        m.update(C=C, Ci=np.linalg.inv(C), zl=zl, N=n, Sc_one=Sc_one, Sc_eff=Sc_eff, mz=mz)
        SL.append(m)
    return SL, lMg

def interp_soff(comp, soff):
    j = np.clip(np.searchsorted(SOFF, soff) - 1, 0, len(SOFF) - 2); t = (soff - SOFF[j])/(SOFF[j+1] - SOFF[j])
    return (1 - t)*comp[1][j] + t*comp[1][j+1]
def model_vec(comp, b, u2h, f, soff, A, mm):
    return (1 + mm)*((1 - f)*comp[0] + f*interp_soff(comp, soff) + A*b*u2h)

FID = dict(f=0.25, soff=80.0, A=1.0, mm=0.0)
def priors(kind, sm):
    if kind == 'none': return None
    pr = dict(f=(0.25, 0.10), soff=(80.0, 40.0), A=(1.0, 0.2), m=(0.0, sm))
    if kind == 'free_mis': pr['f'] = (0.25, 1e3); pr['soff'] = (80.0, 1e4)
    return pr

def signif(SL, lMg, kind, sm):
    pr = priors(kind, sm)
    data = [model_vec(s['TC'], s['bTC'], s['u2h'], **FID) if pr else s['TC'][0] for s in SL]
    best = np.inf; bestp = None
    for i, lM in enumerate(lMg):
        if pr is None:
            c2 = sum((d - s['L'][i][0]) @ s['Ci'] @ (d - s['L'][i][0]) for d, s in zip(data, SL))
            if c2 < best: best, bestp = c2, (lM,)
            continue
        def F(x):
            f, so, A, mm = x
            if not (0 <= f <= 1 and SOFF[0] <= so <= SOFF[-1]): return 1e12
            c2 = 0
            for d, s in zip(data, SL):
                v = d - model_vec(s['L'][i], s['bL'][i], s['u2h'], f, so, A, mm); c2 += v @ s['Ci'] @ v
            for k, val in zip(('f', 'soff', 'A', 'm'), x): c2 += ((val - pr[k][0])/pr[k][1])**2
            return c2
        res = min((minimize(F, x0, method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-4, 'maxiter': 3000})
                   for x0 in ([0.25, 80, 1, 0], [0.6, 150, 1, 0.02], [0.05, 40, 1.1, -0.02])), key=lambda r: r.fun)
        if res.fun < best: best, bestp = res.fun, (lM, *res.x)
    return np.sqrt(best), bestp

def mc_check(SL, lMg, kind, sm, nmc=300, seed=7):
    """Second method: nuisances drawn from the priors + noise; both models fitted with nuisances linearised about the
    fiducial point (f, A, m linear; s_off on its grid), Gaussian priors; Delta chi^2 = min_LCDM - min_TC."""
    pr = priors(kind, sm); rng = np.random.default_rng(seed); out = []
    chol = [np.linalg.cholesky(s['C']) for s in SL]
    def design(comp, b, u2h, so):
        base = model_vec(comp, b, u2h, FID['f'], so, 1.0, 0.0)
        cols = [interp_soff(comp, so) - comp[0], b*u2h, base]      # d/df, d/dA, d/dm
        return base, np.array(cols).T
    def fit(y, comps, bs, so_list):
        best = np.inf
        for so in so_list:
            F = np.zeros((3, 3)); g = np.zeros(3); c0 = 0
            for yy, s, comp, b in zip(y, SL, comps, bs):
                base, X = design(comp, b, s['u2h'], so); r = yy - base
                F += X.T @ s['Ci'] @ X; g += X.T @ s['Ci'] @ r; c0 += r @ s['Ci'] @ r
            P = np.diag([1/pr['f'][1]**2, 1/pr['A'][1]**2, 1/pr['m'][1]**2]); mu = np.array([pr['f'][0] - FID['f'], pr['A'][0] - 1, pr['m'][0]])
            Fp = F + P; gp = g + P @ mu
            x = np.linalg.solve(Fp, gp); c2 = c0 - 2*x @ g + x @ F @ x + (x - mu) @ P @ (x - mu) + ((so - pr['soff'][0])/pr['soff'][1])**2
            best = min(best, c2)
        return best
    for _ in range(nmc):
        f = np.clip(rng.normal(*pr['f']), 0, 1) if kind != 'free_mis' else rng.uniform(0, 0.5)
        so = np.clip(rng.normal(*pr['soff']), SOFF[0], SOFF[-1]) if kind != 'free_mis' else rng.uniform(30, 200)
        A = rng.normal(*pr['A']); mm = rng.normal(*pr['m'])
        y = [model_vec(s['TC'], s['bTC'], s['u2h'], f, so, A, mm) + L @ rng.standard_normal(len(Rm)) for s, L in zip(SL, chol)]
        cT = fit(y, [s['TC'] for s in SL], [s['bTC'] for s in SL], SOFF)
        cL = min(fit(y, [s['L'][i] for s in SL], [s['bL'][i] for s in SL], SOFF) for i in range(len(lMg)))
        out.append(cL - cT)
    out = np.array(out); return np.sqrt(max(np.median(out), 0)), out.mean(), np.mean(out > 9)

if __name__ == "__main__":
    def N_in(A): return np.mean([count(0.01, ZT, A, 12.85, 13.75, k) for k in ('ST', 'T08')])*f_gp
    # ---- checks of the ingredients ----
    zl = 0.02; R = np.array([100., 300., 1000., 2000.])
    a, b = DS2h_unit(zl, R), DS2h_check(zl, R)
    print(f"two-halo DeltaSigma (b=1) at z=0.02, R = {R.astype(int)} kpc: Hankel {np.round(a, 3)} | direct projection {np.round(b, 3)} Msun/pc^2")
    print(f"Tinker 2010 bias: M200c = 2e13 -> {bias_T10(2e13, zl):.2f}; 5e12 -> {bias_T10(5e12, zl):.2f}; 5e13 -> {bias_T10(5e13, zl):.2f}")
    s = setup(zl, fbp=0.035); M0 = s['Mp'] + s['Mdm']
    print(f"smooth LCDM 2e13 at z=0.02, bins 1,5,9,12: bin-averaged {np.round(components(M0)[0][[0, 4, 8, 11]], 2)}, model.dsig at bin centres {np.round(dsig(M0, Rm)[[0, 4, 8, 11]], 2)}")
    print(f"one-halo at 1-2 Mpc vs two-halo x b: {np.round(components(M0)[0][[10, 11]], 3)} vs {np.round(bias_T10(2e13, zl)*DS2h_unit(zl, Rm[[10, 11]]), 3)}")
    print(f"mass conservation: M_p(<20 Mpc) / M(<20 Mpc) = {Mproj(M0, np.array([1.99e4]))[0]/M0[-1]:.4f}")
    # grid dependence of the TC wall profile: old projection (dsig) against this one, for two 3D grids
    r_save = r.copy(); zt_ = 0.0235
    for nr in (1500, 6000):
        globals()['r'] = np.geomspace(1, 2e4, nr); Mw = profiles(zt_, 0.005, ZT)['_M']
        print(f"TC wall profile z={zt_}, f_b=0.005, 3D grid {nr}: old projection {np.round(dsig(Mw, Rm)[:7], 1)} | bin-averaged shells {np.round(components(Mw)[0][:7], 1)}", flush=True)
    globals()['r'] = r_save
    for zl_ in (0.01, 0.02, 0.035):
        for zm, dz in ((0.7, 0.02), (0.9, 0.002)):
            e = 1/Sc_inv_eff(zl_, zm); o = Sigcrit(zl_, zm)
            print(f"Sigma_crit z_l={zl_} median z_s {zm}: single plane {o:.0f}, n(z)-averaged {e:.0f} Msun/pc^2 (ratio {e/o:.3f}); "
                  f"photo-z shift {dz} -> {100*abs(np.log(Sc_inv_eff(zl_, zm, dz)/Sc_inv_eff(zl_, zm))):.2f}% in DeltaSigma; "
                  f"peculiar velocity 300 km/s -> {100*300/(c_kms*zl_):.0f}% in D_l", flush=True)
    # ---- forecasts ----
    rows = (('current', 5000.0, 7, 0.7, np.hypot(0.02, 0.004)), ('Stage IV', 7500.0, 30, 0.9, np.hypot(0.005, 0.0005)))
    for sv, A, ne, zm, sm in rows:
        N = N_in(A)
        for fbp in (0.035, 0.005):
            SL0, lMg = build(sv, fbp, N, ne, zm, sys_on=False)
            s0, p0 = signif(SL0, lMg, 'none', sm)
            dM = sum((s_['MOND'][0] - s_['TC'][0]) @ s_['Ci'] @ (s_['MOND'][0] - s_['TC'][0]) for s_ in SL0)
            print(f"{sv:8s} f_b={fbp}: no systematics (bin-averaged projection) vs LCDM {s0:.2f} sigma, vs MOND {np.sqrt(dM):.2f} sigma", flush=True)
            SL, lMg = build(sv, fbp, N, ne, zm, sys_on=True)
            s1, p1 = signif(SL, lMg, 'prior', sm); s2, p2 = signif(SL, lMg, 'free_mis', sm)
            line = (f"{sv:8s} N={N:.0f} f_b={fbp}: no systematics {s0:.1f} sigma | with systematics (priors) {s1:.1f} sigma "
                    f"[LCDM best logM {p1[0]:.2f}, f_mis {p1[1]:.2f}, s_off {p1[2]:.0f}, A_2h {p1[3]:.2f}, m {p1[4]:+.3f}] | "
                    f"miscentring free {s2:.1f} sigma [f_mis {p2[1]:.2f}, s_off {p2[2]:.0f}]")
            if sv == 'current':
                mc1 = mc_check(SL, lMg, 'prior', sm); mc2 = mc_check(SL, lMg, 'free_mis', sm)
                line += f" | Monte Carlo (linearised): priors median {mc1[0]:.1f} sigma (mean dchi2 {mc1[1]:.1f}); free {mc2[0]:.1f} sigma (mean {mc2[1]:.1f})"
            print(line, flush=True)
