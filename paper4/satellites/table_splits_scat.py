"""Table splits (satellites / field dwarfs / faint field dwarfs / total) at the shared-intrinsic-scatter optima
(fit_shared_scat_apgal_pred.out and _noIC1613). Usage: python3 table_splits_scat.py"""
import os, re, contextlib, io, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
AP = ("Fornax:1000000;Leo I:1000000;NGC 147:1000000;NGC 185:1000000;Draco:1000000;VV 124:1000000;Andromeda II:2.34;"
      "IC 1613:1.09;NGC 6822:1.44;Cassiopeia III:1.30;Andromeda VII:1.59;Andromeda XXI:1.59;Andromeda XXV:2.01")
for tag, excl in (('', ''), ('_noIC1613', 'IC 1613')):
    os.environ.update(EST='apgal', APGAL=AP, ROT='1', ROTALL='1', BIN='fit', CUT='pace', SCAT='elves', MMIN='8.0', SCATINT='pred', EXCL=excl)
    s = open(os.path.join(HERE, 'fit_noise.py')).read(); s = s[:s.index('print(f"EST=')]
    g = {'__file__': os.path.join(HERE, 'fit_noise.py'), '__name__': 'tbl'}
    with contextlib.redirect_stdout(io.StringIO()): exec(s, g)
    t = open(os.path.join(HERE, f'fit_shared_scat_apgal_pred{tag}.out')).read()
    m = re.search(r"shared f = ([\d.]+), sigma_b = ([\d.]+) km/s: TC [\d.]+ \(log A ([\d.]+);.*LCDM [\d.]+ \(log A ([\d.]+);", t)
    f, sb, lT, lL = map(float, m.groups()); g['FL'][0] = f
    K, NS, FA = g['KEEP'], g['NS'], g['FAINT']
    e = {k: g['m2lnL_each'](k, la, 0.0, sb) for k, la in (('surv', lT), ('LCDM', lL))}
    sat = lambda k: e[k][:NS][K[:NS]].sum(); iso = lambda k: e[k][NS:][K[NS:]].sum(); fnt = lambda k: e[k][FA & K].sum()
    print(f"{tag or 'adopted'}: f {f:.3f}, sigma_b {sb:.3f}: satellites {sat('surv'):.1f} / {sat('LCDM'):.1f} | field {iso('surv'):.1f} / {iso('LCDM'):.1f} "
          f"| faint {fnt('surv'):.1f} / {fnt('LCDM'):.1f} | total {e['surv'][K].sum():.2f} / {e['LCDM'][K].sum():.2f} | LCDM - TC {e['LCDM'][K].sum() - e['surv'][K].sum():+.2f}")
