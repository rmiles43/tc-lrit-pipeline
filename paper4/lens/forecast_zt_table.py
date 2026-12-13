"""TC-LRIT IV Section 7 forecast table at the group epoch z_T = 0.037: shape noise only, with large-scale
structure (nonlinear boost 1 and 3), against MOND, and with the fit cut at 700 kpc. Run from .work."""
import numpy as np, sys
exec(open('lens/forecast_zt.py').read().split('if __name__ == "__main__":')[0])
f_gp = 0.3
def N_in(zlo, zhi, A): return np.mean([count(zlo, zhi, A, 12.85, 13.75, k) for k in ('ST', 'T08')]) * f_gp
for sv, A, ne, zs_ in (('current', 5000.0, 7, 0.7), ('Stage IV', 7500.0, 30, 0.9)):
    N = N_in(0.01, 0.037, A)
    for fbp in (0.035, 0.005):
        o0 = forecast_zt(0.037, 0.01, 0.037, N, ne, zs_, fbp, lss=False)
        o1 = forecast_zt(0.037, 0.01, 0.037, N, ne, zs_, fbp, boost=1.0)
        o3 = forecast_zt(0.037, 0.01, 0.037, N, ne, zs_, fbp, boost=3.0)
        o7 = forecast_zt(0.037, 0.01, 0.037, N, ne, zs_, fbp, Rmax=700)
        print(f"{sv:8s} N={N:.0f} f_b={fbp}: vs LCDM shape only {o0['sigL']:.1f}; with LSS {o3['sigL']:.1f}-{o1['sigL']:.1f}; "
              f"vs MOND {o3['sigM']:.1f}-{o1['sigM']:.1f}; R<=700 kpc {o7['sigL']:.1f}", flush=True)
