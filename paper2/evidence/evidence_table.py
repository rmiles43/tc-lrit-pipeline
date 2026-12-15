"""One combined evidence table for TC-LRIT II (referee point B5). Every term is ln of a likelihood or evidence ratio,
TC against Lambda-CDM (positive favours TC), taken from the paper's own results; postulates chosen after seeing data are
charged an Occam penalty per element, under two conventions: AIC (1 nat each) and BIC (ln(n)/2 each, n = the data points
of the test that motivated it). Two independent tallies (term by term, and from the summed -2 ln L and penalty counts)
must agree. Elements whose motivating data are not fitted here (deficit cap: SPARC; spherical capacity: DiskMass;
barycentre: group lensing) are charged in TC-LRIT IV with those data, not here. Usage: python3 paper2/evidence/evidence_table.py"""
import numpy as np
n_dw, n_mw = 79, 10
rows = [  # (term, d(-2lnL) LCDM - TC or None, AIC nats, BIC nats, source)
    ("Local Group dwarfs, adopted model (shared intrinsic scatter)", 5.72, 0.0, 0.0, "Section 10: LCDM - TC = +5.72 (exploratory)"),
    ("P12 (tidal boundary), one TC parameter", None, -1.0, -0.5*np.log(n_dw), "Section 10; ln 79 / 2"),
    ("P12 look-elsewhere (1 of 7 responses to the faint dwarfs)", None, -np.log(7), -np.log(7), "Section 11: three boundaries + four other responses (bounding.py, dwarf_alternatives.py); ln 3 if boundaries only"),
    ("Milky Way outer mass, 20-100 kpc", -(14.6 - 7.7), 0.0, 0.0, "Section 10 table: chi2 14.6 (TC, wall) vs 7.7 (LCDM)"),
    ("'Why now': observer within 0.44 Gyr of the switch", None, -2.8, -2.8, "Section 8: probability 0.06"),
    ("P11 look-elsewhere (1 of 7 cosmic-field laws)", None, -np.log(7), -np.log(7), "Section 11: factor about 7"),
    ("Nucleon clock P10 (1 of 3 clocks)", None, -np.log(3), -np.log(3), "Section 11: three clocks tried"),
    ("Wall-vertex reading (1 of 13 candidate rules)", None, -np.log(13), -np.log(13), "Section 11: thirteen candidates"),
]
print(f"{'term':58s} {'ln B (AIC)':>10s} {'ln B (BIC)':>10s}  source")
tA = tB = 0.0
for t, d, a, b, src in rows:
    la = (d/2 if d is not None else 0) + a; lb = (d/2 if d is not None else 0) + b; tA += la; tB += lb
    print(f"{t:58s} {la:+10.2f} {lb:+10.2f}  {src}")
print(f"{'Total (positive favours TC)':58s} {tA:+10.2f} {tB:+10.2f}")
# second tally: data terms and penalties summed separately
data = sum(d for _, d, _, _, _ in rows if d is not None)/2
penA = sum(a for _, d, a, _, _ in rows); penB = sum(b for _, d, _, b, _ in rows)
print(f"check: data {data:+.2f} nats, penalties {penA:+.2f} (AIC) / {penB:+.2f} (BIC); totals {data + penA:+.2f} / {data + penB:+.2f}")
print("Not charged here (their data are fitted in TC-LRIT IV): deficit cap, spherical capacity, barycentre.")
d0 = rows[0][1]/2
print(f"Without the exploratory dwarf term (pre-registered dwarf test confirmatory): {tA - d0:+.2f} (AIC) / {tB - d0:+.2f} (BIC)")
print(f"Without the intrinsic scatter the dwarf term is -3.30 (LCDM by 6.6), and the totals fall by 6.16 nats.")
print(f"The lensing test is not in the table: current data are forecast at 1.4 sigma with all systematics (ln B ~ 1) and Stage IV at 2.7-3.7 sigma (ln B ~ 4-7) if TC is right.")
