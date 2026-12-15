"""Referee point A3 (fourth round): the group-lensing significance for the subsample that X-ray data can classify.
erass_feasibility.py gives the fraction of groups whose hot-gas fraction can be measured inside r2500:
  eRASS1 (current data): 10-33% at S/N >= 5, 23-63% at S/N >= 3;
  4x the eRASS1 exposure (the later eROSITA scans combined; used with Stage IV): 30-74% at S/N >= 5, 50-100% at S/N >= 3.
Method 1: the full forecast of forecast_sys2.py (all systematics, misclassified fraction f_c = 0.2, nuisances fitted)
          rerun with the group count multiplied by the classifiable fraction.
Method 2: the all-systematics significance of the full sample scaled by sqrt(fraction) (statistics-limited scaling).
Run from .work:  SURVEY=current|stage4 [FBS=0.035,0.005] [FRACS=...] python3 lens/forecast_classifiable.py (about 5 min per row)"""
import numpy as np, os
src = open('lens/forecast_sys2.py').read().rsplit('if __name__ == "__main__":', 1)[0]
exec(src)
FULL = {'current': {0.035: 1.38, 0.005: 1.88}, 'stage4': {0.035: 2.71, 0.005: 3.70}}   # forecast_sys2_*.out, ALL
FRACS = {'current': (0.10, 0.23, 0.33, 0.63), 'stage4': (0.30, 0.50, 0.74, 1.00)}
if os.environ.get('FRACS'): FRACS[SURVEY] = tuple(float(x) for x in os.environ['FRACS'].split(','))
FBS = tuple(float(x) for x in os.environ.get('FBS', '0.035,0.005').split(','))
def N_in(A): return np.mean([count(0.01, ZT, A, 12.85, 13.75, k) for k in ('ST', 'T08')])*f_gp
rows = {'current': ('current', 5000.0, 7, 0.7, np.hypot(0.02, 0.004)), 'stage4': ('Stage IV', 7500.0, 30, 0.9, np.hypot(0.005, 0.0005))}
sv, A, ne, zm, sm = rows[SURVEY]; N0 = N_in(A)
for fbp in FBS:
    for fr in FRACS[SURVEY]:
        rng = np.random.default_rng(11)
        SL, lMg = build(sv, fbp, N0*fr, ne, zm, sys_on=True); SL = augment(SL, lMg, fbp, rng)
        allv, _ = signif2(SL, lMg, sm, FC)
        print(f"{sv:8s} f_b={fbp}: classifiable fraction {fr:.2f} (N = {N0*fr:.0f}): method 1 {allv:.2f} sigma | "
              f"method 2 {FULL[SURVEY][fbp]*np.sqrt(fr):.2f} sigma", flush=True)
