"""Referee point B3 (third round): freeze the advance dwarf predictions beside the lensing test.
Reads paper4/satellites/p12_predictions_scat.out (adopted model, shared intrinsic scatter) and a5_sample_size_scat.out and
writes prereg/dwarf_prereg.json.  Usage: python3 prereg/make_dwarf_prereg.py"""
import re, json, os
HERE = os.path.dirname(os.path.abspath(__file__)); SAT = os.path.join(HERE, '..', 'paper4', 'satellites')
t = open(os.path.join(SAT, 'p12_predictions_scat.out')).read().split('-- check')[0]
q = r"([\d.]+) \(([\d.]+)-([\d.]+)\)"
out = {"description": "TC-LRIT advance predictions for faint isolated dwarfs, frozen before their dispersions are measured",
       "model": {"fit": "adopted model of TC-LRIT II Section 11: per-galaxy apertures, ELVES scatter at slope 2.39, rotation (k = 1/3, ln B > 1), tidal cut, shared binary dispersion and intrinsic scatter",
                 "TC_logA": 6.904, "LCDM_logA": 6.596, "sigma_b_kms": 1.811, "intrinsic_scatter_f": 0.186,
                 "code": "paper4/satellites/p12_predictions_fit.py (FIT=scat)"},
       "decision_rule": "for each measured galaxy, the log ratio of the observable predictive densities (TC with P12 against LCDM) at the measured dispersion with its error; summed over galaxies; |sum| > 2.3 (factor 10) is decisive",
       "galaxies": {}}
for blk in re.split(r"\n(?=\S)", t):
    m = re.match(r"(Tucana B|Pegasus W|Leo P \(R_e [\d.]+\))\s+([\d.]+)\s+([\d.]+) \|\s+" + q + r"\s+" + q + r"\s+([\d.]+)\s+" + q, blk)
    if not m: continue
    g = m.groups(); o = re.search(r"TC\s+" + q + r", LCDM\s+" + q, blk).groups()
    out["galaxies"][g[0]] = {"P_survive": float(g[1]),
        "TC_P12_intrinsic_kms": {"median": float(g[3]), "p16": float(g[4]), "p84": float(g[5])},
        "LCDM_intrinsic_kms": {"median": float(g[10]), "p16": float(g[11]), "p84": float(g[12])},
        "TC_P12_observable_kms": {"median": float(o[0]), "p16": float(o[1]), "p84": float(o[2])},
        "LCDM_observable_kms": {"median": float(o[3]), "p16": float(o[4]), "p84": float(o[5])}}
s = open(os.path.join(SAT, 'a5_sample_size_scat.out')).read()
out["sample_size"] = {"note": "galaxies needed to separate the models by a factor 10, by measurement error eps (columns: mean, 50%, 84% of trials)",
                      "rows": [l.strip() for l in s.splitlines() if re.match(r"(Tucana B|Pegasus W|Leo P)", l)]}
json.dump(out, open(os.path.join(HERE, 'dwarf_prereg.json'), 'w'), indent=1)
print(json.dumps(out["galaxies"], indent=1)[:1500]); print(len(out["sample_size"]["rows"]), "sample-size rows")
