"""Figure 5 of TC-LRIT II from the frozen pre-registration (prereg/lensing_prereg.json, written by fig_prereg.py):
stacked DeltaSigma (top) and the ratio to the refitted Lambda-CDM profile (bottom), current data and Stage IV.
Usage: python3 paper4/lens/fig5_plot.py"""
import json, os, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
d = json.load(open(os.path.join(REPO, 'prereg', 'lensing_prereg.json'))); R = np.array(d['R_kpc'])
fig, axs = plt.subplots(2, 2, figsize=(9.2, 5.6), sharex=True, sharey='row', gridspec_kw={'height_ratios': [2.2, 1]})
for j, sv in enumerate(('current', 'Stage IV')):
    s = d['surveys'][sv]; ty = s['typical']; bp = s['baryon-poor']
    T = np.array(ty['stack']['TC']); L = np.array(ty['stack']['LCDM_refit']); M = np.array(ty['stack']['MOND'])
    e = np.sqrt(np.diag(np.array(ty['stack']['cov']))); Tb = np.array(bp['stack']['TC']); Lb = np.array(bp['stack']['LCDM_refit'])
    rws = [x['r_wall_kpc'] for x in ty['slices']]; sig = ty['significance_all_systematics']['all_systematics_sigma']
    a, b = axs[0, j], axs[1, j]
    for ax in (a, b): ax.axvspan(min(rws), max(rws), color='#eeeeee', zorder=0, label='wall radius across slices' if ax is a else None)
    a.errorbar(R, T, yerr=e, fmt='o', color='#1f77b4', ms=4, capsize=0, label='TC (truth), stacked, with error')
    a.plot(R, L, '-', color='#d95f02', lw=1.6, label=f"ΛCDM refitted (log M₂₀₀ = {ty['LCDM_best']['log10M200']:.2f})")
    a.plot(R, M, '--', color='#555555', lw=1.3, label='MOND'); a.plot(R, Tb, ':', color='#1f77b4', lw=1.2, label='TC, baryon-poor groups')
    a.set_yscale('log'); a.set_title(f"{sv}: typical gas-poor groups, {sig:.1f}σ against ΛCDM", fontsize=9); a.grid(alpha=0.3)
    b.axhline(1, color='#d95f02', lw=1.2); b.errorbar(R, T/L, yerr=e/L, fmt='o', color='#1f77b4', ms=3.5, capsize=0)
    b.plot(R, Tb/Lb, ':', color='#1f77b4', lw=1.2); b.plot(R, M/L, '--', color='#555555', lw=1.1)
    b.set_xscale('log'); b.set_xlabel('R (kpc)'); b.set_ylim(0.3, 1.5); b.grid(alpha=0.3)
axs[0, 0].set_ylabel('ΔΣ (M☉/pc²)'); axs[1, 0].set_ylabel('ratio to ΛCDM'); axs[0, 0].legend(fontsize=7, loc='lower left')
fig.suptitle('Fig. 5  Stacked ΔΣ of gas-poor groups at 0.01 < z < 0.037 (top) and its ratio to the refitted ΛCDM profile (bottom)', fontsize=8.5, x=0.01, ha='left')
fig.tight_layout(); fig.savefig(os.path.join(REPO, 'figures', 'II5_lensing.png'), dpi=150); print('saved figures/II5_lensing.png')
