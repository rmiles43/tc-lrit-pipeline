"""Referee points B3 (third round) and A2 (fourth round: selection rule and candidates): freeze the advance dwarf predictions beside the lensing test.
Reads paper4/satellites/p12_predictions_scat.out (adopted model, shared intrinsic scatter) and a5_sample_size_scat.out and
writes prereg/dwarf_prereg.json.  Usage: python3 prereg/make_dwarf_prereg.py"""
import re, json, os
HERE = os.path.dirname(os.path.abspath(__file__)); SAT = os.path.join(HERE, '..', 'paper4', 'satellites')
t = open(os.path.join(SAT, 'p12_predictions_scat.out')).read().split('-- check')[0]
q = r"([\d.]+) \(([\d.]+)-([\d.]+)\)"
out = {"description": "TC-LRIT advance predictions for faint isolated dwarfs, frozen before their dispersions are measured",
       "model": {"fit": "adopted model of TC-LRIT II Section 10: per-galaxy apertures, ELVES scatter at slope 2.39, rotation (k = 1/3, ln B > 1), tidal cut, shared binary dispersion and intrinsic scatter",
                 "TC_logA": 6.904, "LCDM_logA": 6.596, "sigma_b_kms": 1.811, "intrinsic_scatter_f": 0.186,
                 "code": "paper4/satellites/p12_predictions_fit.py (FIT=scat)"},
       "decision_rule": "for each measured galaxy, the log ratio of the observable predictive densities (TC with P12 against LCDM) at the measured dispersion with its error; summed over galaxies; |sum| > 2.3 (factor 10) is decisive",
       "selection": {"frozen": "2026-12-15",
                     "rule": "a galaxy enters the confirmatory test if (i) L_V < 1e6 Lsun (M_V fainter than -10.2), the faint regime of TC-LRIT II Section 10; (ii) its tidal (Jacobi) radius about the nearest giant (M* > 1e10 Msun) exceeds its capacity radius, so that TC with P12 predicts TC alone; (iii) no stellar velocity dispersion from resolved-star spectroscopy was published before the freeze date. Galaxies without a frozen prediction below are predicted with the frozen model and code from their published photometry before their dispersion is read.",
                     "candidates_at_freeze": {"Tucana B": "Sand et al. 2022, ApJL 935, L17 (D = 1.4 Mpc, nearest galaxy ~500 kpc)",
                                              "Leo P": "McQuinn et al. 2015 (D = 1.6 Mpc, M_V = -9.27)",
                                              "Antlia B": "Sand et al. 2015, ApJL 812, L13 (D = 1.29 Mpc, M_V = -9.7, NGC 3109 association)",
                                              "Hedgehog (dw1322m2053)": "Li et al. 2024, ApJL 975, L23 (D = 2.4 Mpc, M* ~ 10^5.8 Msun, no galaxy within 1 Mpc)"},
                     "just_outside_the_cut": {"Pavo": "Mutlu-Pakdil et al. 2026, ApJ 997, 271 (M_V = -10.62), reported as a sensitivity only"},
                     "control_near_a_giant": "Pegasus W keeps survivors under P12; there the models agree"},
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
