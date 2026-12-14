"""Absolute goodness of fit of TC and Lambda-CDM for the Local Group dwarfs (referee point A2).

Each model at its fitted normalisation and the shared binary dispersion (fit_shared.py), in the adopted setting
(per-galaxy apertures, rotation of every dwarf, ELVES scatter, tidal cut). The statistic is the fit's own
T = sum_i -2 ln L_i, with L_i the halo-marginalised likelihood (split-normal errors, as in fit_noise.py).
Method 1: posterior-predictive Monte Carlo. For each galaxy draw a halo mass from its weights, predict the dispersion,
          add the measurement error and recompute T; p = P(T_sim >= T_obs).
Method 2: exact. The predictive density of each galaxy's dispersion is integrated on a grid, which gives each L_i's
          distribution exactly; the 79 distributions are convolved (FFT) to give T's, and each galaxy's
          probability-integral transform u_i = P(sigma_sim < sigma_obs) is computed by quadrature.
Usage: python3 gof_dwarfs.py [tag]   (tag '' = no intrinsic scatter; '_cnfw', '_dc14' cored optima; '_scat' = fitted intrinsic scatter)"""
import os, sys, re, contextlib, io, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
TAG = sys.argv[1] if len(sys.argv) > 1 else ''
AP = ("Fornax:1000000;Leo I:1000000;NGC 147:1000000;NGC 185:1000000;Draco:1000000;VV 124:1000000;Andromeda II:2.34;"
      "IC 1613:1.09;NGC 6822:1.44;Cassiopeia III:1.30;Andromeda VII:1.59;Andromeda XXI:1.59;Andromeda XXV:2.01")
os.environ.update(EST='apgal', APGAL=AP, ROT='1', ROTALL='1', BIN='fit', CUT='pace', SCAT='elves', MMIN='8.0',
                  CORE={'': 'none', '_cnfw': 'cnfw', '_dc14': 'dc14', '_scat': 'none'}[TAG],
                  SCATINT='pred')
s = open(os.path.join(HERE, 'fit_noise.py')).read(); s = s[:s.index('print(f"EST=')]
__file__ = os.path.join(HERE, 'fit_noise.py')
with contextlib.redirect_stdout(io.StringIO()): exec(s)
if TAG == '_scat':    # intrinsic scatter about the prediction, fitted and shared (fit_shared_scat.py)
    t = open(os.path.join(HERE, 'fit_shared_scat_apgal_pred.out')).read()
    m = re.search(r"shared f = ([\d.]+), sigma_b = ([\d.]+) km/s: TC [\d.]+ \(log A ([\d.]+);.*LCDM [\d.]+ \(log A ([\d.]+);", t)
    FL[0] = float(m.group(1)); SB, LA = float(m.group(2)), {'surv': float(m.group(3)), 'LCDM': float(m.group(4))}
else:
    t = open(os.path.join(HERE, f'fit_shared_apgal{TAG}.out')).read()
    m = re.search(r"shared sigma_b = ([\d.]+) km/s: TC [\d.]+ \(log A ([\d.]+);.*LCDM [\d.]+ \(log A ([\d.]+);", t)
    SB, LA = float(m.group(1)), {'surv': float(m.group(2)), 'LCDM': float(m.group(3))}
F = FL[0]
def widths(i, po):     # split-normal widths below/above the prediction, with the intrinsic scatter about it
    return np.sqrt(EP[i]**2 + (F*po)**2), np.sqrt(EM[i]**2 + (F*po)**2)
idx = np.where(KEEP)[0]; names = [GAL[i][0] for i in idx]
norm = np.sqrt(EM*EP)                                         # the likelihood's constant factor (fit_noise.lk_table, no floor)

def m2lnL_single(po_grid, w, i, Sv):
    """-2 ln L_i for trial observed values Sv (array), marginalised over the halo grid."""
    wp, wm = widths(i, po_grid)
    e = np.where(po_grid[None, :] > Sv[:, None], wp[None, :], wm[None, :])
    lk = np.exp(-0.5*((po_grid[None, :] - Sv[:, None])/e)**2)*(np.sqrt(EM[i]*EP[i])/np.sqrt(wp*wm))[None, :]
    return -2*np.log(np.maximum(np.trapezoid(w[None, :]*lk, MG, axis=1), 1e-300))

rng = np.random.default_rng(3); NMC = int(os.environ.get('NMC', '40000'))
for mode in ('surv', 'LCDM'):
    w_all = weights(LA[mode], 0.0); po_all = np.sqrt(P[mode]**2 + SB**2)
    Tobs = m2lnL_each(mode, LA[mode], 0.0, SB)[KEEP].sum()
    # ---- method 1: Monte Carlo ----
    Tsim = []
    for ch in range(NMC//4000):
        Tc = np.zeros(4000)
        for i in idx:
            w = w_all[i]; cdf = np.concatenate([[0], np.cumsum(0.5*(w[1:] + w[:-1])*np.diff(MG))]); cdf /= cdf[-1]
            mm = np.interp(rng.random(4000), cdf, MG); po = np.interp(mm, MG, po_all[i])
            wp, wm = widths(i, po); z = rng.standard_normal(4000); Ssim = po + z*np.where(z < 0, wp, wm)
            Tc += m2lnL_single(po_all[i], w, i, Ssim)
        Tsim.append(Tc)
    Tsim = np.concatenate(Tsim)
    p_mc = np.mean(Tsim >= Tobs)
    # ---- method 2: exact predictive densities, convolution, PIT ----
    dT = 0.02; NT = int(4000/dT); pdfT = np.zeros(NT); pdfT[0] = 1.0; u = []
    for i in idx:
        w = w_all[i]; wp, wm = widths(i, po_all[i]); scale = max(wp.max(), wm.max())
        Sg = np.linspace(po_all[i].min() - 8*scale, po_all[i].max() + 8*scale, 4000)   # untruncated: the likelihood's error model
        e = np.where(Sg[:, None] < po_all[i][None, :], wp[None, :], wm[None, :])  # residual below the prediction uses the upper error
        dens = np.trapezoid(w[None, :]*np.exp(-0.5*((Sg[:, None] - po_all[i][None, :])/e)**2)*(np.sqrt(2/np.pi)/(wp + wm))[None, :], MG, axis=1)
        dens /= np.trapezoid(dens, Sg)
        u.append(np.trapezoid(np.where(Sg < S[i], dens, 0), Sg))
        Ti = m2lnL_single(po_all[i], w, i, Sg); h_ = np.zeros(NT)
        np.add.at(h_, np.clip((Ti/dT).astype(int), 0, NT - 1), dens*np.gradient(Sg))
        pdfT = np.fft.irfft(np.fft.rfft(pdfT, 2*NT)*np.fft.rfft(h_, 2*NT), 2*NT)[:NT]; pdfT = np.maximum(pdfT, 0); pdfT /= pdfT.sum()
    p_ex = pdfT[int(Tobs/dT):].sum(); u = np.array(u)
    from scipy.stats import kstest
    ks = kstest(u, 'uniform').pvalue
    lab = 'TC' if mode == 'surv' else 'LCDM'
    out = [n for n, ui in zip(names, u) if ui < 0.01 or ui > 0.99]
    print(f"{lab:4s} (log A {LA[mode]:.3f}, sigma_b {SB:.2f}, intrinsic scatter {F:.3f}): T_obs = {Tobs:.2f} for {len(idx)} galaxies; "
          f"predictive mean {Tsim.mean():.1f}, 95% range {np.percentile(Tsim, 2.5):.1f}-{np.percentile(Tsim, 97.5):.1f}; "
          f"p = {p_mc:.1e} (Monte Carlo, {NMC}; {int(p_mc*NMC)} exceed) | {p_ex:.1e} (exact); PIT KS p = {ks:.2f}; "
          f"galaxies outside the central 98%: {', '.join(out) if out else 'none'}", flush=True)
    worst = np.argsort(-np.abs(u - 0.5))[:5]
    print("     most discrepant: " + ", ".join(f"{names[k]} (u = {u[k]:.3f})" for k in worst))
