"""With the mass-conserving, bin-averaged projection of forecast_sys.py (no observational systematics, LSS boost 1):
(1) the forecast across Planck's +/-1 sigma in Omega_m (group epochs 0.026 and 0.049, as in forecast_zt.py), and
(2) a Monte Carlo of 400 noisy stacks at the Planck epoch for current data, Lambda-CDM's mass refitted each time.
Replaces the corresponding lines of forecast_zt.out. Run from .work:  python3 lens/forecast_sys_epochs.py"""
import numpy as np, sys
sys.argv = ['x']
exec(open('lens/forecast_sys.py').read().rsplit('if __name__ == "__main__":', 1)[0])
def Nin(zhi, A): return np.mean([count(0.01, zhi, A, 12.85, 13.75, k) for k in ('ST', 'T08')])*f_gp
for zT, lab in ((0.037, 'Planck 2018'), (0.049, 'Planck -1 sigma'), (0.026, 'Planck +1 sigma')):
    globals()['ZT'] = zT
    for fbp in (0.035, 0.005):
        for sv, A, ne, zm in (('current', 5000.0, 7, 0.7), ('Stage IV', 7500.0, 30, 0.9)):
            N = Nin(zT, A); SL, g = build(sv, fbp, N, ne, zm, sys_on=False)
            sL = np.sqrt(min(sum((s['L'][i][0] - s['TC'][0]) @ s['Ci'] @ (s['L'][i][0] - s['TC'][0]) for s in SL) for i in range(len(g))))
            sM = np.sqrt(sum((s['MOND'][0] - s['TC'][0]) @ s['Ci'] @ (s['MOND'][0] - s['TC'][0]) for s in SL))
            line = f"{lab:16s} z_T={zT} f_b={fbp} {sv:8s} N={N:.0f}: vs LCDM {sL:.1f} sigma, vs MOND {sM:.1f} sigma"
            if zT == 0.037 and sv == 'current':
                rng = np.random.default_rng(11); ch = [np.linalg.cholesky(s['C']) for s in SL]; d = []
                for _ in range(400):
                    y = [s['TC'][0] + L @ rng.standard_normal(len(Rm)) for s, L in zip(SL, ch)]
                    cT = sum((yy - s['TC'][0]) @ s['Ci'] @ (yy - s['TC'][0]) for yy, s in zip(y, SL))
                    cL = min(sum((yy - s['L'][i][0]) @ s['Ci'] @ (yy - s['L'][i][0]) for yy, s in zip(y, SL)) for i in range(len(g)))
                    d.append(cL - cT)
                d = np.array(d); line += f" | Monte Carlo 400: median {np.sqrt(max(np.median(d), 0)):.1f} sigma, mean dchi2 {d.mean():.1f}, P(dchi2>9) {np.mean(d > 9):.2f}"
            print(line, flush=True)
