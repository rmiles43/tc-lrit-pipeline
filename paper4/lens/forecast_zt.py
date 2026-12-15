"""Group-lensing forecast at the current switch epoch (TC-LRIT II Section 10, TC-LRIT IV Section 7).

Updates forecast2.py, which used z_T = 0.062 and an assumed 140 gas-poor groups over 0.01 < z < 0.05:
  * the switch epoch is an input (group epoch 0.037 for Planck 2018; 0.049 / 0.026 at Planck -/+1 sigma in Omega_m);
  * group numbers come from the halo mass function (Sheth-Tormen and Tinker 2008, two methods) over the
    lensing footprint that overlaps eRASS1, times a gas-poor fraction;
  * the Fisher significance is checked by a Monte Carlo of noisy stacked profiles with Lambda-CDM's mass refitted.
Run from .work:  python3 lens/forecast_zt.py
"""
import numpy as np, sys, os
sys.argv = ['x']
exec(open('lens/forecast.py').read().rsplit('if __name__=="__main__":', 1)[0])
exec(open('lens/lss.py').read())
from scipy.integrate import quad, simpson

# ---------------- halo mass function (two methods) ----------------
rho_m = 2.775e11 * h**2 * Om          # Msun / Mpc^3
kk = np.geomspace(1e-4, 100, 6000); Pk = Plin0(kk)
def sigma_M(M, z):
    R = (3 * M / (4 * np.pi * rho_m))**(1 / 3); x = kk * R
    W = 3 * (np.sin(x) - x * np.cos(x)) / x**3
    return np.sqrt(simpson(Pk * W**2 * kk**2 / (2 * np.pi**2), x=kk)) * D(z)
def dndlnM(M, z, kind):
    s = sigma_M(M, z); s2 = sigma_M(M * 1.02, z); dlns = -(np.log(s2) - np.log(s)) / np.log(1.02)
    if kind == 'ST':
        nu = 1.686 / s; a, p, A = 0.707, 0.3, 0.3222
        f = A * np.sqrt(2 * a / np.pi) * (1 + (a * nu**2)**(-p)) * nu * np.exp(-a * nu**2 / 2)
    else:  # Tinker et al. 2008, Delta = 200 mean
        A, a, b, c_ = 0.186, 1.47, 2.57, 1.19
        f = A * ((s / b)**(-a) + 1) * np.exp(-c_ / s**2)
    return rho_m / M * f * dlns
M200m_over_M200c = 1.25   # NFW c = 5 at z ~ 0; the profiles use M200 (critical)
def n_groups(lM_lo, lM_hi, z, kind):
    lM = np.linspace(lM_lo, lM_hi, 25) + np.log10(M200m_over_M200c)
    return simpson([dndlnM(10**m, z, kind) for m in lM], x=lM * np.log(10))   # per Mpc^3
def count(zlo, zhi, area_deg2, lM_lo, lM_hi, kind):
    fsky = area_deg2 / 41253.0
    dV = lambda z: 4 * np.pi * fsky * Dc(z)**2 * c_kms / (H0 * E(z))
    zz = np.linspace(zlo, zhi, 15)
    return simpson([dV(z) * n_groups(lM_lo, lM_hi, z, kind) for z in zz], x=zz)

# ---------------- forecast at a given switch epoch ----------------
_cov = {}
def forecast_zt(zT, zlo, zhi, Ntot, neff, zs_src, fbp, boost=1.0, nsl=6, mc=0, seed=1, lss=True, Rmax=2000):
    edges = np.linspace(zlo, zhi, nsl + 1); zc = 0.5 * (edges[1:] + edges[:-1])
    dV = np.array([quad(lambda z: Dc(z)**2 / E(z), a, b)[0] for a, b in zip(edges[:-1], edges[1:])])
    Nz = Ntot * dV / dV.sum()
    lMg = np.linspace(12.6, 13.8, 25); chiL = np.zeros_like(lMg); chiM = 0.0
    slices = []
    for zl, N in zip(zc, Nz):
        P = profiles(zl, fbp, zT); Sc = Sigcrit(zl, zs_src); Dl = DA(zl) * 1e3
        key = (round(zl, 5), zs_src, boost)
        if key not in _cov: _cov[key] = cov_annuli(Rb / Dl, zs_src, boost) * Sc**2
        sh = sigma_bins(zl, 1.0, neff, zs_src)**2
        sel = Rm <= Rmax
        C = ((np.diag(sh) + (_cov[key] if lss else 0)) / N)[np.ix_(sel, sel)]; Ci = np.linalg.inv(C)
        L = np.array([lcdm_dsig(zl, fbp, m)[sel] for m in lMg]); P['TC'] = P['TC'][sel]; P['MOND'] = P['MOND'][sel]
        for i in range(len(lMg)): d = L[i] - P['TC']; chiL[i] += d @ Ci @ d
        dm = P['MOND'] - P['TC']; chiM += dm @ Ci @ dm
        slices.append((P['TC'], L, C, Ci, P['rw']))
    out = dict(sigL=np.sqrt(chiL.min()), sigM=np.sqrt(chiM), bestM=lMg[np.argmin(chiL)],
               rw=[s[4] for s in slices], Nz=Nz)
    if mc:   # Monte Carlo: TC is the truth; refit Lambda-CDM's mass on each noisy stack
        rng = np.random.default_rng(seed); dchi = []
        chol = [np.linalg.cholesky(s[2]) for s in slices]
        for _ in range(mc):
            cL = np.zeros_like(lMg); cT = 0.0
            for (T, L, C, Ci, rw), Lc in zip(slices, chol):
                y = T + Lc @ rng.standard_normal(len(T))
                r = y - T; cT += r @ Ci @ r
                for i in range(len(lMg)): r = y - L[i]; cL[i] += r @ Ci @ r
            dchi.append(cL.min() - cT)
        dchi = np.array(dchi)
        out['mc_median'] = np.sqrt(max(np.median(dchi), 0)); out['mc_frac3'] = np.mean(dchi > 9)
        out['mc_mean'] = dchi.mean()
    return out

if __name__ == "__main__":
    # ---- 1. group counts: check the 140 of TC-LRIT IV against the mass function ----
    print("Group counts, M200c = 10^12.85-10^13.75 Msun (+/-0.45 dex about the 2e13 model), per 1000 deg^2:")
    for zlo, zhi in ((0.01, 0.05), (0.01, 0.025), (0.01, 0.035)):
        a = count(zlo, zhi, 1000, 12.85, 13.75, 'ST'); b = count(zlo, zhi, 1000, 12.85, 13.75, 'T08')
        print(f"  {zlo}-{zhi}: Sheth-Tormen {a:.1f}, Tinker 2008 {b:.1f}", flush=True)
    A_cur, f_gp = 5000.0, 0.3     # lensing footprint inside eRASS1 (deg^2); gas-poor fraction
    A_s4 = 7500.0                 # Euclid/LSST inside the eROSITA-DE half sky
    for lab, A in (('current', A_cur), ('Stage IV', A_s4)):
        n05 = np.mean([count(0.01, 0.05, A, 12.85, 13.75, k) for k in ('ST', 'T08')]) * f_gp
        print(f"  {lab}: {A:.0f} deg^2 x gas-poor fraction {f_gp}: {n05:.0f} gas-poor groups at 0.01-0.05", flush=True)

    # ---- 2. forecast at the switch epoch ----
    def N_in(zlo, zhi, A): return np.mean([count(zlo, zhi, A, 12.85, 13.75, k) for k in ('ST', 'T08')]) * f_gp
    print("\nForecast, TC truth; Lambda-CDM M200 refitted; LSS covariance included (boost 1)")
    for zT, lab in ((0.037, 'Planck 2018 (group epoch 0.037)'), (0.049, 'Planck -1 sigma (0.049)'), (0.026, 'Planck +1 sigma (0.026)')):
        zhi = min(zT, 0.05)
        for fbp in (0.035, 0.005):
            for sv, A, ne, zs_ in (('current', A_cur, 7, 0.7), ('Stage IV', A_s4, 30, 0.9)):
                N = N_in(0.01, zhi, A)
                o = forecast_zt(zT, 0.01, zhi, N, ne, zs_, fbp, mc=(400 if (zT == 0.037 and sv == 'current') else 0))
                s = (f"  {lab:32s} f_b={fbp:5.3f} {sv:8s}: N={N:4.0f} at 0.01-{zhi:.3f}; TC vs LCDM {o['sigL']:.1f} sigma, vs MOND {o['sigM']:.1f} sigma")
                if 'mc_median' in o: s += f" | Monte Carlo median {o['mc_median']:.1f} sigma, mean dchi2 {o['mc_mean']:.1f}, P(dchi2>9) {o['mc_frac3']:.2f}"
                print(s, flush=True)
    # ---- 3. the old assumption at the new epoch: 140 groups spread over 0.01-0.05 ----
    for fbp in (0.035, 0.005):
        o = forecast_zt(0.037, 0.01, 0.05, 140, 7, 0.7, fbp)
        print(f"  140 groups over 0.01-0.05 (TC-LRIT IV's assumption), z_T = 0.037, f_b={fbp}: {o['sigL']:.1f} sigma vs LCDM; "
              f"walls by slice {np.round(o['rw']).astype(int)} kpc", flush=True)
