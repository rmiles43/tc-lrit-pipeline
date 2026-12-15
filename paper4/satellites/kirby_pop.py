"""TC-LRIT II Section 10 and Appendix C: the Kirby et al. (2014) comparison with population mass-to-light ratios (irregulars 1.0: NGC 6822,
IC 1613, Pegasus dIrr, Leo A, Aquarius; transition 1.5: VV 124, Phoenix, Leo T; old 2.0: Cetus, Tucana, Eridanus II,
And XXVIII; satellites 2.0), as in the fits, in place of M*/L_V = 2 for all. TC alone, stars only; Jeans and Wolf estimators
(field_dwarfs.py's sigma_TC). Usage: python3 kirby_pop.py"""
import os, numpy as np
s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'field_dwarfs.py')).read()
s = s[:s.index('print("Satellites (Paper IV machinery)')]
__file__ = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'field_dwarfs.py'); exec(s)
POP = {'NGC 6822': 1.0, 'IC 1613': 1.0, 'Pegasus dIrr': 1.0, 'Leo A': 1.0, 'Aquarius': 1.0, 'VV 124': 1.5, 'Phoenix': 1.5, 'Leo T': 1.5}
FAINT = (('Phoenix', -9.89, 0.274, 0.30, 9.3), ('Leo T', -8.3, 0.167, 0.12, 7.5), ('Tucana', -9.54, 0.284, 0.48, 6.2),
         ('Eridanus II', -7.1, 0.280, 0.48, 6.9), ('And XXVIII', -9.1, 0.316, 0.42, 6.6))
for U2, lab in ((None, 'population M*/L'), (2.0, 'M*/L = 2 for all (as before)')):
    rb = [(n, *[x/s_ for x in sigma_TC(L, Re, U=(U2 or POP.get(n, 2.0)))]) for n, d, L, Re, s_, em, ep, HI in FD]
    rf = [(n, *[x/s_ for x in sigma_TC(10**(-0.4*(MV-4.83)), a*np.sqrt(1-e), U=(U2 or POP.get(n, 2.0)))]) for n, MV, a, e, s_ in FAINT]
    print(f"{lab}: seven brighter isolated dwarfs, TC alone median pred/obs {np.median([x[1] for x in rb]):.2f} (Wolf {np.median([x[2] for x in rb]):.2f}); "
          f"five faint {np.median([x[1] for x in rf]):.2f} (Wolf {np.median([x[2] for x in rf]):.2f})")
    print("   " + ", ".join(f"{n} {a:.2f}" for n, a, w in rb + rf))
Ls = np.array([x[3] for x in rows]); rs = stats(1e6, 'TC')[2]
print(f"satellites (M*/L = 2, old populations): L_V > 1e6 median {np.median(rs[Ls > 1e6]):.2f}; faint range median {np.median(rs[(Ls >= 6e4/3) & (Ls <= 8e5*3)]):.2f}")
