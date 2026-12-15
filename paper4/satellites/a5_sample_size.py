"""TC-LRIT II Section 10 and Appendix C, referee point A5: how many faint dwarfs far from any giant, measured to what precision, separate TC (P12)
from Lambda-CDM at 3 sigma, under the adopted model (ELVES scatter at slope 2.39, each model's fitted normalisation, fit_noise.py).
Templates: Tucana B and Leo P (R_e = 0.25 kpc) as in p12_predictions_fit.py; Pegasus W, near M31, as a control.
For each model the intrinsic dispersion is sampled over the halo distribution (400 quantiles, P12 survivors included for TC);
the observed dispersion is sigma_obs = sqrt(sigma^2 + sigma_b^2), sigma_b = 0.9 km/s (the binary dispersion fitted for LCDM; 0 for TC,
so 0.9 is the conservative common choice), measured with fractional precision eps (sigma_obs/sigma ~ 1/sqrt(2 N_stars) for N_stars
members plus velocity errors). Per galaxy the expected log-likelihood ratio is 2 KL(p_true || p_other), by (A) numerical
integration on a dispersion grid and (B) Monte Carlo of 20000 mock galaxies; N for 3 sigma is the number of galaxies whose summed
Delta(-2 ln L) reaches 9 (A: in expectation; B: in half and in 84% of 4000 mock samples).
Usage: python3 a5_sample_size.py"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('FIT', 'adopted'); os.environ['NQ'] = '400'
src = open(os.path.join(HERE, 'p12_predictions_fit.py')).read(); src = src[:src.index('print(f"FIT={FIT}')]
sys.argv = ['x']; exec(compile(src, 'p12fit', 'exec'))
rng = np.random.default_rng(1)
def samples(n, L, Re, U, h, d):
    UL[n] = U; laT, _ = PAR['TC']; laL, _ = PAR['LCDM']
    sT = np.array([predict(n, h, d, L, Re, Mp, 'surv') for Mp in masses(L, U, laT, None)])
    sL = np.array([predict(n, h, d, L, Re, Mp, 'LCDM') for Mp in masses(L, U, laL, None)])
    return sT, sL
SB = SBF if FIT == 'scat' else 0.9
FINT = SCATF          # intrinsic scatter, in quadrature with the measurement error eps
def dens(x, s, eps):          # p(sigma_obs = x | model samples s)
    mu = np.sqrt(s**2 + SB**2)[None, :]; sd = np.sqrt(eps**2 + FINT**2)*mu
    return np.mean(np.exp(-0.5*((x[:, None] - mu)/sd)**2)/(np.sqrt(2*np.pi)*sd), axis=1)
TEMPL = [t for t in NEW if t[0] in ('Tucana B', 'Pegasus W', 'Leo P (R_e 0.25)')]
print(f"FIT={FIT}: sigma_b = {SB} km/s, intrinsic scatter {FINT}; Delta = summed Delta(-2 ln L) between the models for N galaxies of one template")
print(f"{'template':17s} {'truth':5s} {'eps':>5s} | {'2KL/gal (A)':>11s} {'mean (B)':>9s} | {'N (A, mean)':>11s} {'N (B, 50%)':>10s} {'N (B, 84%)':>10s}")
for n, L, Re, U, h, d in TEMPL:
    sT, sL = samples(n, L, Re, U, h, d)
    for eps in (0.05, 0.10, 0.20):
        x = np.linspace(0.3, 25, 6000)
        pT, pL = dens(x, sT, eps), dens(x, sL, eps)
        for truth, pa, pb, sa in (('TC', pT, pL, sT), ('LCDM', pL, pT, sL)):
            m = pa > 1e-300
            kl2 = 2*np.trapezoid(pa[m]*np.log(pa[m]/np.maximum(pb[m], 1e-300)), x[m])
            # Monte Carlo: draw truth galaxies, observe, score
            st = rng.choice(sa, 20000); obs = np.sqrt(st**2 + SB**2)*(1 + np.sqrt(eps**2 + FINT**2)*rng.standard_normal(20000))
            obs = np.clip(obs, 0.31, 24.9)
            la_, lb_ = np.log(np.maximum(np.interp(obs, x, pa), 1e-300)), np.log(np.maximum(np.interp(obs, x, pb), 1e-300))
            dper = 2*(la_ - lb_)
            NA = int(np.ceil(9/kl2)) if kl2 > 0 else 10**9
            def nB(qtile):
                for N in range(1, 401):
                    tot = dper[rng.integers(0, 20000, (4000, N))].sum(axis=1)
                    if np.quantile(tot, 1 - qtile) >= 9: return N
                return '>400'
            print(f"{n:17s} {truth:5s} {eps:5.2f} | {kl2:11.2f} {dper.mean():9.2f} | {NA:11d} {str(nB(0.5)):>10s} {str(nB(0.84)):>10s}", flush=True)
