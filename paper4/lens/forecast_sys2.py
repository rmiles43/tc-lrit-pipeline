"""Referee point B1 (third round): the lensing forecast with the four effects previously left out.
On top of forecast_sys.py (miscentring, two-halo term, n(z)-averaged Sigma_crit, calibration, lens distances):
  * halo-to-halo scatter: each stacked group has its own mass (drawn from the Tinker et al. 2008 mass function over
      M200 = 10^12.85-10^13.75) and concentration (0.15 dex lognormal about c = 5 (M/2e13)^-0.1); the covariance of the
      per-group TC profiles, divided by the slice's group count, is added to shape noise and LSS; the mean concentration of
      the stack is a nuisance of the Lambda-CDM fit, ln c with a prior of +-0.10 (the spread of published c-M relations);
  * misclassified groups: a fraction f_c of the 'gas-poor' stack is gas-rich, which in TC has not converted (no wall);
      the TC truth is (1 - f_c) TC + f_c (gas-rich, unconverted); fiducial f_c = 0.2 (and 0.3 as a variant);
  * source dilution by group members and intrinsic alignments of physically associated sources: after correction, a
      residual multiplicative error beta (100 kpc / R) on DeltaSigma, prior +-0.02 (dilution) and +-0.01 (alignments),
      combined in quadrature as one nuisance (same radial shape).
Significance: sqrt(min chi^2) of Lambda-CDM (mass and all nuisances free, Gaussian priors) against the TC truth.
Second method: nuisances folded into the covariance (C + sum_k J_k s_k^2 J_k^T, J at Lambda-CDM's best point) and only the
mass fitted.  Run from .work:  SURVEY=current|stage4 python3 lens/forecast_sys2.py
"""
import numpy as np, os
from scipy.optimize import minimize
exec(open('lens/forecast_sys.py').read().rsplit('if __name__ == "__main__":', 1)[0])
SURVEY = os.environ.get('SURVEY', 'current'); FC = float(os.environ.get('FC', '0.2')); NDRAW = int(os.environ.get('NDRAW', '120'))
DLNC = 0.3; S_LNC = 0.10; S_BETA = np.hypot(0.02, 0.01); gR = 100.0/Rm
def cvir(M): return 5.0*(M/2e13)**-0.1
def augment(SL, lMg, fbp, rng):
    for s in SL:
        zl = s['zl']; sx = 300.0/(c_kms*zl)
        # Lambda-CDM derivative in ln c (centred and miscentred parts)
        s['dL'] = []
        for i, lM in enumerate(lMg):
            M = 10**lM; q = setup(zl, M200=M, c=cvir(M)*np.exp(DLNC), fbp=fbp*2e13/M); cp = components(q['Mp'] + q['Mdm'], sx)
            q0 = setup(zl, M200=M, c=cvir(M), fbp=fbp*2e13/M); c0 = components(q0['Mp'] + q0['Mdm'], sx)
            s['L'][i] = c0; s['dL'].append(((cp[0] - c0[0])/DLNC, (cp[1] - c0[1])/DLNC))
        # gas-rich (unconverted) contaminant
        q = setup(zl, fbp=fbp); s['NW'] = components(q['Mr'] + q['Mdm'], sx)
        # halo-to-halo covariance from per-group TC profiles
        lMs = np.linspace(12.85, 13.75, 200); w = np.array([dndlnM(10**x, zl, 'T08') for x in lMs]); w /= w.sum()
        rw = max(vf_kpc_Gyr*(age(zl) - age(ZT)), 0.0); prof_ = []
        for _ in range(NDRAW):
            M = 10**rng.choice(lMs, p=w); c = cvir(M)*np.exp(np.log(10)*0.15*rng.standard_normal())
            q = setup(zl, M200=M, c=c, fbp=fbp); Mt = tc_wall(q['Mp'], q['Mdm'], rw)[0] if rw > 0 else q['Mp'] + q['Mdm']
            prof_.append(binavg(interpM(Mproj(Mt, RE))))
        s['Cint'] = np.cov(np.array(prof_).T)/s['N']
        s['C2'] = s['C'] + s['Cint']; s['Ci2'] = np.linalg.inv(s['C2'])
    return SL
def Lvec(s, i, f, so, A, mm, lnc, beta):
    c0, cm = s['L'][i]; d0, dm = s['dL'][i]
    comp = (c0 + lnc*d0, cm + lnc*dm)
    return (1 + mm)*(1 - beta*gR)*((1 - f)*comp[0] + f*interp_soff(comp, so) + A*s['bL'][i]*s['u2h'])
def truth(s, fc):
    tc = model_vec(s['TC'], s['bTC'], s['u2h'], **FID); nw = model_vec(s['NW'], s['bTC'], s['u2h'], **FID)
    return (1 - fc)*tc + fc*nw
def signif2(SL, lMg, sm, fc, use_int=True, use_c=True, use_beta=True):
    pr = dict(f=(0.25, 0.10), soff=(80.0, 40.0), A=(1.0, 0.2), m=(0.0, sm), lnc=(0.0, S_LNC), beta=(0.0, S_BETA))
    data = [truth(s, fc) for s in SL]; Ci = [s['Ci2'] if use_int else s['Ci'] for s in SL]; best = (np.inf, None)
    for i, lM in enumerate(lMg):
        def F(x):
            f, so, A, mm, lnc, beta = x
            if not use_c: lnc = 0.0
            if not use_beta: beta = 0.0
            if not (0 <= f <= 1 and SOFF[0] <= so <= SOFF[-1]): return 1e12
            c2 = sum((d - Lvec(s, i, f, so, A, mm, lnc, beta)) @ C_ @ (d - Lvec(s, i, f, so, A, mm, lnc, beta)) for d, s, C_ in zip(data, SL, Ci))
            for k, v in zip(('f', 'soff', 'A', 'm', 'lnc', 'beta'), x): c2 += ((v - pr[k][0])/pr[k][1])**2
            return c2
        r = min((minimize(F, x0, method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-4, 'maxiter': 6000})
                 for x0 in ([0.25, 80, 1, 0, 0, 0], [0.5, 150, 1, 0.02, 0.1, 0.01], [0.05, 40, 1.1, -0.02, -0.1, -0.01])), key=lambda r: r.fun)
        if r.fun < best[0]: best = (r.fun, (lM, *r.x))
    return np.sqrt(best[0]), best[1]
def signif_cov(SL, lMg, sm, fc):
    """Second method: nuisances folded into the covariance at Lambda-CDM's fiducial nuisances; mass only fitted."""
    sig = dict(f=0.10, soff=40.0, A=0.2, mm=sm, lnc=S_LNC, beta=S_BETA); x0 = dict(f=0.25, so=80.0, A=1.0, mm=0.0, lnc=0.0, beta=0.0)
    best = np.inf
    for i, lM in enumerate(lMg):
        c2 = 0
        for s in SL:
            base = Lvec(s, i, **x0); J = []
            for k, h in (('f', 0.02), ('so', 8.0), ('A', 0.04), ('mm', 0.01), ('lnc', 0.02), ('beta', 0.005)):
                xx = dict(x0); xx[k] += h; J.append((Lvec(s, i, **xx) - base)/h)
            J = np.array(J).T; P = np.diag([sig['f'], sig['soff'], sig['A'], sig['mm'], sig['lnc'], sig['beta']])**2
            Cf = s['C2'] + J @ P @ J.T; v = truth(s, fc) - base; c2 += v @ np.linalg.solve(Cf, v)
        best = min(best, c2)
    return np.sqrt(best)
if __name__ == "__main__":
    def N_in(A): return np.mean([count(0.01, ZT, A, 12.85, 13.75, k) for k in ('ST', 'T08')])*f_gp
    rows = {'current': ('current', 5000.0, 7, 0.7, np.hypot(0.02, 0.004)), 'stage4': ('Stage IV', 7500.0, 30, 0.9, np.hypot(0.005, 0.0005))}
    sv, A, ne, zm, sm = rows[SURVEY]; N = N_in(A); rng = np.random.default_rng(11)
    for fbp in (0.035, 0.005):
        SL, lMg = build(sv, fbp, N, ne, zm, sys_on=True); SL = augment(SL, lMg, fbp, rng)
        base, _ = signif2(SL, lMg, sm, 0.0, use_int=False, use_c=False, use_beta=False)
        e_int, _ = signif2(SL, lMg, sm, 0.0, use_int=True, use_c=False, use_beta=False)
        e_c, _ = signif2(SL, lMg, sm, 0.0, use_int=False, use_c=True, use_beta=False)
        e_fc, _ = signif2(SL, lMg, sm, FC, use_int=False, use_c=False, use_beta=False)
        e_b, _ = signif2(SL, lMg, sm, 0.0, use_int=False, use_c=False, use_beta=True)
        allv, p = signif2(SL, lMg, sm, FC); all3, _ = signif2(SL, lMg, sm, 0.3)
        chk = signif_cov(SL, lMg, sm, FC)
        rat = np.mean([np.sqrt(np.diag(s['Cint'])/np.diag(s['C'])) for s in SL], axis=0)
        print(f"{sv:8s} N={N:.0f} f_b={fbp}: earlier systematics {base:.2f} sigma | + halo-to-halo covariance {e_int:.2f} | + concentration nuisance {e_c:.2f} | "
              f"+ misclassified f_c={FC} {e_fc:.2f} | + dilution/alignments {e_b:.2f} | ALL {allv:.2f} sigma (f_c 0.3: {all3:.2f}) "
              f"[LCDM logM {p[0]:.2f}, f_mis {p[1]:.2f}, s_off {p[2]:.0f}, A {p[3]:.2f}, m {p[4]:+.3f}, ln c {p[5]:+.3f}, beta {p[6]:+.3f}] | "
              f"second method (covariance) {chk:.2f} sigma | halo-to-halo / other noise per bin (rms, slices averaged): {np.round(rat, 2)}", flush=True)
