"""TC-LRIT IV Section 7 forecast table recomputed with the mass-conserving, bin-averaged projection of forecast_sys.py
(replaces forecast_zt_table.out, whose point projection of the wall shell depends on the grid). No observational
systematics here; forecast_sys.py adds them. Run from .work:  python3 lens/forecast_sys_table.py"""
import numpy as np, sys
sys.argv = ['x']
exec(open('lens/forecast_sys.py').read().rsplit('if __name__ == "__main__":', 1)[0])
def sig(SL, lMg, key='L', Rmax=2000):
    sel = Rm <= Rmax; out = []
    for s in SL:
        C = s['C'][np.ix_(sel, sel)]; out.append((np.linalg.inv(C), sel))
    if key == 'MOND':
        return np.sqrt(sum((s['MOND'][0] - s['TC'][0])[sel] @ Ci @ (s['MOND'][0] - s['TC'][0])[sel] for s, (Ci, sel) in zip(SL, out)))
    return np.sqrt(min(sum((s['L'][i][0] - s['TC'][0])[sel] @ Ci @ (s['L'][i][0] - s['TC'][0])[sel] for s, (Ci, sel) in zip(SL, out))
                       for i in range(len(lMg))))
for sv, A, ne, zm in (('current', 5000.0, 7, 0.7), ('Stage IV', 7500.0, 30, 0.9)):
    N = np.mean([count(0.01, ZT, A, 12.85, 13.75, k) for k in ('ST', 'T08')])*f_gp
    for fbp in (0.035, 0.005):
        S0, g = build(sv, fbp, N, ne, zm, sys_on=False, lss=False)
        S1, g = build(sv, fbp, N, ne, zm, sys_on=False, boost=1.0)
        S3, g = build(sv, fbp, N, ne, zm, sys_on=False, boost=3.0)
        print(f"{sv:8s} N={N:.0f} f_b={fbp}: vs LCDM shape only {sig(S0, g):.1f}; with LSS {sig(S3, g):.1f}-{sig(S1, g):.1f}; "
              f"vs MOND {sig(S3, g, 'MOND'):.1f}-{sig(S1, g, 'MOND'):.1f}; R<=700 kpc {sig(S1, g, Rmax=700):.1f}", flush=True)
