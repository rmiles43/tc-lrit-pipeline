"""One table of the dwarf analysis variants (referee point B1): Delta(-2 ln L) = LCDM - TC (positive favours TC), without and
with the shared intrinsic scatter, read from the stored fits. Usage: python3 variant_table.py"""
import json, re, os
H = os.path.dirname(os.path.abspath(__file__))
A = json.load(open(os.path.join(H, 'syst_marg_runs.json'))); B = json.load(open(os.path.join(H, 'syst_marg_scat_runs.json')))
d = lambda R, k: R[k]['L'] - R[k]['TC']
def shared(f, pat=r"LCDM - TC = ([+-][\d.]+)"):
    m = re.findall(pat, open(os.path.join(H, f)).read()); return float(m[-1]) if m else None
rows = [
 ("Adopted: per-galaxy apertures, cusps, k = 1/3, ln B > 1", d(A, 'aperture|none|0.3333333|1'), d(B, 'aperture|none|0.3333333|1')),
 ("Whole-galaxy dispersions", d(A, 'whole|none|0.3333333|1'), d(B, 'whole|none|0.3333333|1')),
 ("Wolf's mass at r_1/2", d(A, 'wolf|none|0.3333333|1'), d(B, 'wolf|none|0.3333333|1')),
 ("Rotation weight k = 1/2", d(A, 'aperture|none|0.5|1'), d(B, 'aperture|none|0.5|1')),
 ("Rotation only where ln B > 3", d(A, 'aperture|none|0.3333333|3'), d(B, 'aperture|none|0.3333333|3')),
 ("LCDM cores: coreNFW in the star-forming dwarfs", d(A, 'aperture|cnfw|0.3333333|1'), d(B, 'aperture|cnfw|0.3333333|1')),
 ("LCDM cores: Di Cintio et al. in every dwarf", d(A, 'aperture|dc14|0.3333333|1'), d(B, 'aperture|dc14|0.3333333|1')),
 ("Without IC 1613 (post hoc)", shared('fit_shared_apgal_noIC1613.out'), shared('fit_shared_scat_apgal_pred_noIC1613.out')),
 ("Floor on the measured dispersion in place of scatter", None, shared('fit_shared_scat_apgal_obs.out')),
]
print("| Variant | Without intrinsic scatter | With shared intrinsic scatter (adopted) |\n|---|---|---|")
for t, a, b in rows:
    fa = '—' if a is None else f"{a:+.1f}"; fb = '—' if b is None else f"{b:+.1f}"
    print(f"| {t} | {fa} | {fb} |")
print("| All 36 combinations: range; prior-weighted median | −45 to +61; −2.7 | +4.3 to +24.5; +7.9 |")
print("| Likelihood-marginalised over estimator and halo profile | −3.7 | +6.4 |")
print("| Goodness of fit, TC / LCDM (p) | 4 × 10⁻⁵ / 1 × 10⁻³ | 0.60 / 0.60 |")
