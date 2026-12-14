"""Exact-quadrature fixed-sigma totals with the faint (L_V < 1e6) isolated-dwarf subtotal, two integrals (trapezoid, Simpson 4x).
Usage: [CORR=harris] STRIP=NONE PERI=1.0 python3 fit_scatter_faint.py"""
import os, numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(HERE, 'fit_scatter.py')).read(); s = s[:s.index('print(f"STRIP={STRIPv}')]
exec(s)
FA = np.array([False]*NS + [g[3] < 1e6 for g in FLD])
print(f"STRIP={STRIPv} PERI={PERIv} CORR={os.environ.get('CORR','mc')}; A on the 13-point grid as in lcdm_strip.py")
for sg in (0.0, 0.3, 0.6, 1.0):
    row = []
    for mode in ('surv', 'LCDM'):
        v, la = min((tot(mode, la, sg, 'B'), la) for la in np.linspace(6.5, 9.5, 13))
        e = m2lnL_each(mode, la, sg, 'B'); c = m2lnL_each(mode, la, sg, 'C').sum()
        row.append(f"{e[:NS].sum():.0f} + {e[NS:].sum():.1f} = {v:.1f} (Simpson {c:.1f}), faint {e[FA].sum():.1f}")
    print(f"  {sg:.1f}: TC {row[0]} | LCDM {row[1]}")
for mode, lab in (('surv', 'TC'), ('LCDM', 'LCDM')):
    best = min((minimize(lambda x: tot(mode, x[0], abs(x[1])), [la0, s0], method='Nelder-Mead').fun, la0, s0) for la0 in (5.5, 6.5) for s0 in (1.2, 1.8))
    r = minimize(lambda x: tot(mode, x[0], abs(x[1])), [best[1], best[2]], method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-4})
    print(f"  fitted {lab}: -2lnL {r.fun:.2f} at logA {r.x[0]:.3f}, sigma {abs(r.x[1]):.3f}; Simpson {tot(mode, r.x[0], abs(r.x[1]), 'C'):.2f}")
