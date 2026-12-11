"""Paper I, Appendix F validation table: sigma8 of the plate and of LCDM from CLASS transfer functions.

CLASS's own matter sum (delta_rho_m in perturbations.c, and so d_m, the P(k) file and its printed sigma8) adds cdm,
baryons and massive neutrinos but not the fluid (fld), so for the plate it prints sigma8 = 0.791. Built from the
transfer functions with every component, sigma8 is the same in both models. Check of the method: for LCDM it must
reproduce CLASS's own sigma8 (0.812097) and CLASS's d_m.
Inputs: class_out/{lcdm,plate}_tk.dat (z = 0, from paper1/ini/*_2018_newtonian.ini) and class_out/densities_z0.json.
"""
import json, re
import numpy as np

AS, NS, KSTAR, H = 2.100549e-09, 0.9660499, 0.05, 0.6732117      # the .ini files' primordial spectrum and h
D = json.load(open('class_out/densities_z0.json'))

def cols(f):
    hdr = [l for l in open(f) if l.startswith('#')][-1]
    return [c.strip() for c in re.findall(r'\d+:([^:]+?)(?=\s+\d+:|$)', hdr.strip('#\n '))]

def sigma8(k, T):                       # k in h/Mpc; T = delta at z = 0 per unit primordial curvature
    kk = k * H
    P = 2 * np.pi ** 2 / kk ** 3 * AS * (kk / KSTAR) ** (NS - 1) * T ** 2 * H ** 3     # (Mpc/h)^3
    x = 8. * k; W = 3 * (np.sin(x) - x * np.cos(x)) / x ** 3
    return float(np.sqrt(np.trapezoid(k ** 3 * P * W ** 2 / (2 * np.pi ** 2), np.log(k))))

DM_KEY = "CLASS's d_m (fluid omitted)"
S = {}
for m in ('lcdm', 'plate'):
    f = f'class_out/{m}_tk.dat'; d = np.loadtxt(f); C = {c: d[:, i] for i, c in enumerate(cols(f))}
    r = D[m]; k = C['k (h/Mpc)']; dm = C[r['dm_column']]
    S[m] = {
        'baryons + dark matter': sigma8(k, (r['rho_b'] * C['d_b'] + r['rho_dm'] * dm) / (r['rho_b'] + r['rho_dm'])),
        'all matter (with the 0.06 eV neutrino)': sigma8(k, (r['rho_b'] * C['d_b'] + r['rho_dm'] * dm + r['rho_ncdm'] * C['d_ncdm[0]'])
                                                    / (r['rho_b'] + r['rho_dm'] + r['rho_ncdm'])),
        DM_KEY: sigma8(k, C['d_m'])}
    print(m, ' k range %.2e-%.2f h/Mpc' % (k.min(), k.max()))
    for lab, v in S[m].items(): print(f'   sigma8, {lab:40s} {v:.5f}')
print('\nplate / LCDM - 1:')
for lab in ('baryons + dark matter', 'all matter (with the 0.06 eV neutrino)'):
    print(f'   {lab:40s} {S["plate"][lab] / S["lcdm"][lab] - 1:+.1e}')
c = D['class_printed_sigma8']
print(f"\nmethod check, LCDM: this integral {S['lcdm']['all matter (with the 0.06 eV neutrino)']:.5f} vs CLASS's printed sigma8 {c['lcdm_total']:.6f}"
      f" ({S['lcdm']['all matter (with the 0.06 eV neutrino)'] / c['lcdm_total'] - 1:+.1e})")
print(f"plate, CLASS's d_m: this integral {S['plate'][DM_KEY]:.5f} vs CLASS's printed {c['plate_total_without_fluid']:.6f}")
