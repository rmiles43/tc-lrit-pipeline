"""TC-LRIT II Figure 5 and the lensing pre-registration (referee points B3 and B4).

From forecast_sys.py (bin-averaged shell projection, group epoch z_T = 0.037, six lens slices over 0.01 < z < 0.037,
12 logarithmic bins from 30 kpc to 2 Mpc, gas-poor = hot-gas fraction below 1/2 inside r_2500, M_200 = 10^12.85-10^13.75):
  * each model's predicted Delta Sigma in every slice, at the fiducial nuisances (miscentring 25% of groups at 80 kpc,
    two-halo amplitude 1, multiplicative bias 0), for TC (typical and baryon-poor groups), MOND, and Lambda-CDM refitted
    to TC (its best halo mass and nuisances under the stated priors);
  * the covariance per slice: shape noise and large-scale structure (boost 1), plus the systematic covariance J P J^T
    from the nuisances' prior widths (J the model's derivatives at the fiducial point);
  * the slices stacked with inverse-covariance weights, for the figure.
Writes prereg/lensing_prereg.json (frozen predictions, bins, cuts, priors) and figures/II5_lensing.png.
Check: the significance of the stacked profiles (one vector) is compared with the full slice-by-slice value, which it
must not exceed. Run from .work:  python3 lens/fig_prereg.py"""
import numpy as np, sys, json, os
sys.argv = ['x']
exec(open('lens/forecast_sys.py').read().rsplit('if __name__ == "__main__":', 1)[0])
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
REPO = os.path.abspath('..')
import re as _re
_full = {}
for _sv, _f in (('current', 'lens/forecast_sys2_current.out'), ('Stage IV', 'lens/forecast_sys2_stage4.out')):
    for _l in open(_f):
        _m = _re.search(r"f_b=([\d.]+): .*ALL ([\d.]+) sigma \(f_c 0.3: ([\d.]+)\).*second method \(covariance\) ([\d.]+)", _l)
        if _m: _full[(_sv, float(_m.group(1)))] = dict(all_systematics_sigma=float(_m.group(2)), fc03_sigma=float(_m.group(3)), covariance_method_sigma=float(_m.group(4)))
def N_in(A): return np.mean([count(0.01, ZT, A, 12.85, 13.75, k) for k in ('ST', 'T08')])*f_gp
SURV = (('current', 5000.0, 7, 0.7, np.hypot(0.02, 0.004)), ('Stage IV', 7500.0, 30, 0.9, np.hypot(0.005, 0.0005)))
PRI = dict(f=0.10, soff=40.0, A=0.2, m=None)
out = dict(description="TC-LRIT lensing pre-registration: stacked Delta Sigma of gas-poor groups after the switch",
           cuts=dict(z=[0.01, ZT], slices=6, M200_log10=[12.85, 13.75], gas_poor="hot-gas fraction below 1/2 inside r_2500 (eRASS1)",
                     relaxed=True, radial_bins_kpc=[float(x) for x in Rb], bin_average="area-weighted over each annulus"),
           nuisance_priors=dict(miscentred_fraction=[0.25, 0.10], rayleigh_scale_kpc=[80.0, 40.0], two_halo_amplitude=[1.0, 0.2],
                                multiplicative_bias_sigma={s[0]: float(s[4]) for s in SURV}, peculiar_velocity_kms=300.0,
                                bias_model="Tinker et al. 2010", Sigma_crit="averaged over a Smail n(z), median z_s 0.7 (current) / 0.9 (Stage IV)",
                                halo_to_halo="per-group mass from the Tinker et al. 2008 mass function over the bin, concentration 5 (M/2e13)^-0.1 with 0.15 dex scatter; covariance added",
                                stack_concentration_lnc=[0.0, 0.10], misclassified_gas_rich_fraction=[0.2, 0.1],
                                dilution_and_alignment_beta_at_100kpc=[0.0, 0.022], dilution_shape="(100 kpc / R)"),
           cosmology="Planck 2018; group epoch z_T = 0.037", surveys={}, R_kpc=[float(x) for x in Rm])
fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
for ax, (sv, A, ne, zm, sm) in zip(axs, SURV):
    N = N_in(A); rec = {}
    for fbp, lab in ((0.035, 'typical'), (0.005, 'baryon-poor')):
        SL, lMg = build(sv, fbp, N, ne, zm, sys_on=True)
        sig, best = signif(SL, lMg, 'prior', sm)
        iL = int(np.argmin(np.abs(lMg - best[0]))); fL, soL, AL, mL = best[1:]
        slices = []
        Wsum = 0; dT = 0; dL = 0; dM = 0; Csys_st = 0
        for s in SL:
            T = model_vec(s['TC'], s['bTC'], s['u2h'], **FID)
            L = model_vec(s['L'][iL], s['bL'][iL], s['u2h'], fL, soL, AL, mL)
            M = model_vec(s['MOND'], s['bTC'], s['u2h'], **FID)
            # systematic covariance from the nuisance priors (derivatives of TC's prediction at the fiducial point)
            J = np.array([interp_soff(s['TC'], FID['soff']) - s['TC'][0],
                          FID['f']*(interp_soff(s['TC'], FID['soff'] + 1.0) - interp_soff(s['TC'], FID['soff'])),
                          s['bTC']*s['u2h'], T]).T
            P = np.diag([PRI['f']**2, PRI['soff']**2, PRI['A']**2, sm**2]); Csys = J @ P @ J.T
            Ct = s['C'] + Csys; Wi = np.linalg.inv(Ct)
            Wsum = Wsum + Wi; dT = dT + Wi @ T; dL = dL + Wi @ L; dM = dM + Wi @ M
            slices.append(dict(z=float(s['zl']), N_groups=float(s['N']), r_wall_kpc=float(s['rw']), TC=T.tolist(), LCDM_refit=L.tolist(),
                               MOND=M.tolist(), cov_stat=s['C'].tolist(), cov_sys=Csys.tolist()))
        Cst = np.linalg.inv(Wsum); T_, L_, M_ = Cst @ dT, Cst @ dL, Cst @ dM
        # check: the stacked single vector cannot exceed the slice-by-slice significance (systematics added as covariance)
        dsl = np.sqrt(sum((np.array(x['LCDM_refit']) - np.array(x['TC'])) @ np.linalg.inv(np.array(x['cov_stat']) + np.array(x['cov_sys'])) @
                          (np.array(x['LCDM_refit']) - np.array(x['TC'])) for x in slices))
        dst = np.sqrt((L_ - T_) @ Wsum @ (L_ - T_))
        print(f"{sv:8s} {lab:11s}: N = {N:.0f}; significance with nuisances marginalised {sig:.2f} sigma; with the systematic covariance at "
              f"LCDM's best fit: slice by slice {dsl:.2f}, stacked {dst:.2f} (stacked <= slice by slice: {dst <= dsl + 1e-9}); "
              f"walls {min(x['r_wall_kpc'] for x in slices):.0f}-{max(x['r_wall_kpc'] for x in slices):.0f} kpc", flush=True)
        rec[lab] = dict(significance_sigma=float(sig), significance_all_systematics=_full[(sv, fbp)], LCDM_best=dict(log10M200=float(best[0]), f_mis=float(fL), s_off_kpc=float(soL),
                        A_2h=float(AL), m=float(mL)), slices=slices, stack=dict(TC=T_.tolist(), LCDM_refit=L_.tolist(), MOND=M_.tolist(),
                        cov=Cst.tolist()))
        if lab == 'typical':
            e = np.sqrt(np.diag(Cst))
            ax.errorbar(Rm, T_, yerr=e, fmt='o', color='#1f77b4', ms=4, capsize=0, label='TC (truth), stacked, with error')
            ax.plot(Rm, L_, '-', color='#d95f02', lw=1.6, label=f'ΛCDM refitted (log M₂₀₀ = {best[0]:.2f})')
            ax.plot(Rm, M_, '--', color='#555555', lw=1.3, label='MOND')
            rws = [x['r_wall_kpc'] for x in slices]; ax.axvspan(min(rws), max(rws), color='#eeeeee', zorder=0, label='wall radius across slices')
            ax.set_title(f"{sv}: typical gas-poor groups, {_full[(sv, fbp)]['all_systematics_sigma']:.1f}σ against ΛCDM", fontsize=9)
        else:
            ax.plot(Rm, T_, ':', color='#1f77b4', lw=1.2, label='TC, baryon-poor groups')
    out['surveys'][sv] = dict(area_deg2=A, n_eff_arcmin2=ne, median_zs=zm, **rec)
for ax in axs:
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('R (kpc)'); ax.grid(alpha=0.3)
axs[0].set_ylabel('ΔΣ (M☉/pc²)'); axs[0].legend(fontsize=7, loc='lower left')
fig.suptitle('Fig. 5  Stacked ΔΣ of gas-poor groups at 0.01 < z < 0.037 (error bars: shape noise, large-scale structure and systematics)', fontsize=8.5, x=0.01, ha='left')
fig.tight_layout(); os.makedirs(os.path.join(REPO, 'figures'), exist_ok=True); fig.savefig(os.path.join(REPO, 'figures', 'II5_lensing.png'), dpi=150)
os.makedirs(os.path.join(REPO, 'prereg'), exist_ok=True)
json.dump(out, open(os.path.join(REPO, 'prereg', 'lensing_prereg.json'), 'w'), indent=1)
print('saved figures/II5_lensing.png and prereg/lensing_prereg.json')
