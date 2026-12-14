"""Satellite / isolated / faint-isolated splits of -2 ln L for the rows of Paper II's Section 11 table (shared sigma_b = 0),
at the normalisations found by fit_shared.py. Usage: python3 table_splits.py"""
import os, sys, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = [('ELVES, binaries (shared), tidal cut', dict(ROT='0'), 6.347, 6.077),
        ('+ rotation, isolated only', dict(ROT='1'), 6.267, 6.000),
        ('+ rotation, every dwarf (adopted)', dict(ROT='1', ROTALL='1'), 6.207, 5.895),
        ('adopted, k = 1/2', dict(ROT='1', ROTALL='1', ROTK='0.5'), 6.139, 5.805),
        ('adopted, ln B > 3', dict(ROT='3', ROTALL='1'), 6.239, 5.929),
        ('adopted without IC 1613', dict(ROT='1', ROTALL='1', EXCL='IC 1613'), 6.159, 5.838)]
if len(sys.argv) > 1:
    import json
    cfg = json.loads(sys.argv[1]); os.environ.update(EST=cfg.get('EST', 'jeans'), BIN='fit', CUT='pace', SCAT='elves', MMIN='8.0', **cfg['env'])
    s = open(os.path.join(HERE, 'fit_noise.py')).read(); s = s[:s.index('print(f"EST=')]
    __file__ = os.path.join(HERE, 'fit_noise.py'); exec(s)
    FA = np.array([False]*NS + [g[3] < 1e6 for g in FLD])
    r = []
    for mode, la in (('surv', cfg['T']), ('LCDM', cfg['L'])):
        e = m2lnL_each(mode, la, 0.0, 0.0); r.append((e[:NS][KEEP[:NS]].sum(), e[NS:][KEEP[NS:]].sum(), e[FA & KEEP].sum(), e[KEEP].sum()))
    print(f"{cfg['lab']:40s} | {r[0][0]:.1f} / {r[1][0]:.1f} | {r[0][1]:.1f} / {r[1][1]:.1f} | {r[0][2]:.1f} / {r[1][2]:.1f} | {r[0][3]:.2f} / {r[1][3]:.2f} | LCDM-TC {r[1][3]-r[0][3]:+.2f}")
else:
    import json
    for lab, env, T, L in ROWS:
        out = subprocess.run([sys.executable, __file__, json.dumps(dict(lab=lab, env=env, T=T, L=L))], capture_output=True, text=True).stdout
        print([l for l in out.splitlines() if '|' in l][-1], flush=True)
