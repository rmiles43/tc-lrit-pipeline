"""Where the feedback cores move the dwarf comparison: per-galaxy -2 ln L of Lambda-CDM with cuspy and cored halos, each at its
own fitted normalisation and the shared sigma_b of fit_shared.py, against TC; per-galaxy apertures, rotation, tidal cut, ELVES.
Usage: python3 core_diag.py  (reads the optima from fit_shared_apgal.out, fit_shared_apgal_dc14.out, fit_shared_apgal_cnfw.out)"""
import os, sys, re, subprocess, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
AP = ("Fornax:1000000;Leo I:1000000;NGC 147:1000000;NGC 185:1000000;Draco:1000000;VV 124:1000000;Andromeda II:2.34;"
      "IC 1613:1.09;NGC 6822:1.44;Cassiopeia III:1.30;Andromeda VII:1.59;Andromeda XXI:1.59;Andromeda XXV:2.01")
def optimum(tag):
    t = open(os.path.join(HERE, f'fit_shared_apgal{tag}.out')).read()
    m = re.search(r"shared sigma_b = ([\d.]+) km/s: TC [\d.]+ \(log A ([\d.]+);.*LCDM [\d.]+ \(log A ([\d.]+);", t)
    return float(m.group(1)), float(m.group(2)), float(m.group(3))
if len(sys.argv) > 1:
    cfg = json.loads(sys.argv[1])
    os.environ.update(EST='apgal', APGAL=AP, ROT='1', ROTALL='1', BIN='fit', CUT='pace', SCAT='elves', MMIN='8.0', CORE=cfg['core'])
    s = open(os.path.join(HERE, 'fit_noise.py')).read(); s = s[:s.index('print(f"EST=')]
    __file__ = os.path.join(HERE, 'fit_noise.py'); import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()): exec(s)
    sb, lt, ll = cfg['opt']
    eT = m2lnL_each('surv', lt, 0.0, sb); eL = m2lnL_each('LCDM', ll, 0.0, sb)
    print(json.dumps(dict(names=[g[0] for g in GAL], keep=KEEP.tolist(), ns=NS, T=eT.tolist(), L=eL.tolist())))
else:
    R = {}
    for tag, core in (('', 'none'), ('_cnfw', 'cnfw'), ('_dc14', 'dc14')):
        out = subprocess.run([sys.executable, __file__, json.dumps(dict(core=core, opt=optimum(tag)))], capture_output=True, text=True).stdout
        R[core] = json.loads(out.strip().splitlines()[-1]); R[core]['opt'] = optimum(tag)
    b = R['none']; names = b['names']; keep = np.array(b['keep']); ns = b['ns']
    for core in ('cnfw', 'dc14'):
        c = R[core]; dL = np.array(c['L']) - np.array(b['L'])
        print(f"\nCORE={core} (shared sigma_b {c['opt'][0]:.2f}, LCDM log A {c['opt'][2]:.3f}; cuspy: sigma_b {b['opt'][0]:.2f}, log A {b['opt'][2]:.3f})")
        for lab, sl in (('satellites', slice(0, ns)), ('isolated', slice(ns, None))):
            k = keep[sl]
            print(f"  {lab}: LCDM cuspy {np.array(b['L'])[sl][k].sum():.1f} -> cored {np.array(c['L'])[sl][k].sum():.1f}; TC {np.array(b['T'])[sl][k].sum():.1f} -> {np.array(c['T'])[sl][k].sum():.1f}")
        print("  isolated dwarfs, LCDM cuspy -> cored (TC):")
        for i in range(ns, len(names)):
            print(f"    {names[i]:14s} {b['L'][i]:6.2f} -> {c['L'][i]:6.2f}   (TC {c['T'][i]:6.2f})")
        idx = [i for i in np.argsort(-np.abs(dL)) if i < ns and keep[i]][:6]
        print("  largest satellite changes: " + ", ".join(f"{names[i]} {b['L'][i]:.1f}->{c['L'][i]:.1f}" for i in idx))
        tot = lambda d, k: np.array(d[k])[keep].sum()
        print(f"  totals: LCDM {tot(b, 'L'):.2f} -> {tot(c, 'L'):.2f}; TC {tot(b, 'T'):.2f} -> {tot(c, 'T'):.2f}; LCDM - TC {tot(c, 'L') - tot(c, 'T'):+.2f}")
