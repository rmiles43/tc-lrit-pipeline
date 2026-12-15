# TC-LRIT I–IV: reproduction manifest

Run `./setup_paths.sh` once (it builds `<repo>/.work`, or `$TCLRIT_WORK` if set; no absolute paths are used), then run each command from the directory shown. Python 3 with numpy and scipy; Paper III's contraction also needs ~4 GB RAM. Paper I's Planck fit needs CLASS, Cobaya and the Planck likelihoods (run in Colab).

## TC-LRIT I: cold dark matter
| Table or number | Script | Command |
|---|---|---|
| Dust point D0 = 3e, mu = 2/e, attractor | paper1/dustpoint.py | `python3 dustpoint.py` |
| Coherence: incoherent admixture f_c = 0.019 (Sec. 4, Step 3) | paper1/coh.py | `python3 coh.py` |
| Coexistence fixes mu; vacuum energy and fragmentation (Sec. 4, Step 5) | paper1/tests.py (part 2) | `python3 tests.py` |
| Planck mapping onto generalized-dark-matter limits (Sec. 5) | paper1/tests.py (part 1) | `python3 tests.py` |
| Background fit: Planck distance priors + DESI DR2 BAO, w0 bound | paper1/cmb/bgfit2.py | `python3 cmb/bgfit2.py` |
| Small-scale bound dD/D0 <= 1.3e-22 | paper1/smallscale/grow_lat.py, scan_lat.py | `cd smallscale && python3 scan_lat.py` |
| Formation kappa = 449, M = 617 MeV | paper1/formation_form.py | `python3 formation_form.py` |
| Patched-CLASS Planck + DESI fit (v3.3 run, 2026-12-11): Delta chi2 (physical - LCDM) -0.02 (likelihoods) / +1.42 (with A_planck prior), minimiser noise 1.4-1.6; 95% bound log10 a_f < -5.41 to -5.31 (conservative -5.3, w0 < 3e-17) | paper1/Paper1_Planck_fit_v3.ipynb (run in Colab); results paper1/planck_fit/paper1_results_v3.json, paper1_profile_v3.png; check paper1/planck_fit/profile_check.py | `cd paper1/planck_fit && python3 profile_check.py` (recomputes every number from the results file; the fits themselves need Colab) |
| CLASS check (v3.1): plate vs plain w = 0 fluid 2.7e-6; plate vs LCDM TT 5.0e-4, EE 1.25e-3 (sampling noise; estimated Delta chi2 0.018) | paper1/ini/lcdm_2018_newtonian.ini, fluid0_2018_newtonian.ini, plate_2018_newtonian.ini, compare.py | build CLASS with the notebook's patch cell, run it on the three .ini files, then `python3 compare.py` (see its docstring) |
| Input uncertainties: M = 617 ± 7 MeV, m_c = 5.03 ± 0.06 GeV, T_f = 277 ± 4 GeV, σ/m = 0.145 ± 0.005 | paper1/uncertainties.py | `python3 uncertainties.py` |
| Transfer coupling for C2 vs coherence: incoherent fraction per tick at formation, lowest allowed T_D by operator dimension, reading-2 tension | paper1/c2_coherence.py | `python3 c2_coherence.py` |
| Formation vs the scalar realization: u_max where c_s^2 = 1, state at formation, BEC temperature, symmetric relic if thermalized, dark-gas sound speed | paper1/formation_realization.py | `python3 formation_realization.py` |
| sigma/m forecast: log-space tension (2.0 sigma) and cluster numbers for 3 and 5 sigma | paper1/sigma_forecast.py | `python3 sigma_forecast.py` |
| Cross-section convention (8 pi a^2 for identical bosons) and minimal annihilation channel: lam_s, one-loop shift of sigma/m, Delta N_eff | paper1/annihilation_channel.py | `python3 annihilation_channel.py` |
| Two-body sector: a m = 59, shallow dimer E_B = 1.46 MeV; three-body and capture rates vs H through the transfer era and in halos; coupling-free reading n a^3 at formation | paper1/dimer_check.py | `python3 dimer_check.py` |
| Strip-width convergence of D_m and open ln Z at D_m, D0, D_c (W = 3–7) | paper1/lattice_convergence.py | `python3 lattice_convergence.py` |

## TC-LRIT II: conversion
| Table or number | Script | Command |
|---|---|---|
| Delta f at the switch and today; edge factor V/v_f | paper2/p2_deltaf.py | `python3 p2_deltaf.py` |
| k0 and Damkohler numbers | paper2/p2_k0.py | `python3 p2_k0.py` |
| Vortex lines, angular momentum, stresses, core energy | paper2/angmom.py, stress.py, core.py | `python3 <script>` |
| Merger offsets (SPH) | paper2/sph_merger.py, merger3.py | `python3 sph_merger.py` |

## TC-LRIT III: wall costs
| Table or number | Script | Command |
|---|---|---|
| Exact closed-cluster contraction at D_c = 6e | paper3/a0/clw_pe.py | `cd a0 && python3 clw_pe.py 7 16.31 40` (and 17.69) |
| Horizon requirement eps1 = 16.58 / 17.16 (shape entropy) and Lambda offsets | paper3/exact_horizon.py | `cd a0 && python3 ../exact_horizon.py` |
| Continuum (CNT) reconstruction, eps1 = 17.71; origin of 16.21 | paper3/horizon_bd.py, a0/fopen2.py | `python3 horizon_bd.py` |
| Shape counts to 34 triangles | paper3/a0/shapecount.py | `python3 shapecount.py 34 1` |
| Exact minimum-wall shape counts g(n), n ≤ 240 (hull decomposition; equals shapecount.py for n ≤ 34) | paper3/a0/shapecount_exact.py → shapecount_exact_240.pkl/.out | `cd a0 && python3 shapecount_exact.py 240` (about 40 min; or by wall-level ranges in parallel) |
| Switch shape entropy, peak envelope at 200 triangles (superseded by the exact barrier below) | paper3/p3_switch_entropy.py → p3_switch_entropy.out | `python3 p3_switch_entropy.py` |
| Exact bubble free energies in closed plate, strips 7–11 wide | paper3/switch/bubble.py, scan.py → scan_W*_D*.pkl | `python3 scan.py 9 2.2` (seconds per D at W = 9) |
| One-extra-wall shape counts (checked against enumeration to n = 22) | paper3/switch/hc_extra.py → extra_walls_146-150.pkl | `python3 hc_extra.py 1 146,147,148,149,150` (about 14 min) |
| Attempt count ln N (P10): N = N_b c t / d_p, t = age at the switch; 244.05 Milky Way, 242.0 / 248.0 / 251.0 dwarf / group / cluster; checks: projected-spacing clock (note of 6 Nov), self-consistent window from the exact barrier | paper3/switch/lnN.py → lnN.out | `python3 lnN.py` |
| Switch as a fixed Omega_Lambda (0.665 Milky Way) and z_T by assumed cosmology (Planck +-1 sigma, DESI DR2, Pantheon+, DES-SN5YR); H0 independence; group walls by cosmology | paper3/switch/cosmo_sens.py → cosmo_sens.out | `python3 cosmo_sens.py` |
| Milky Way walls and outer-mass fit at Planck +-1 sigma in Omega_m | paper4/mw/zt_cosmo.py → zt_cosmo.out | `python3 zt_cosmo.py` (in paper4/mw) |
| Error budget of z_T: rate sum, P10 target, strip width (W = 12 at D = 1.9 and 2.2), fit residuals at the dominant sizes, exact counts one wall above the minimum at every dominant size, attempt count, wall cost, Omega_m | paper3/switch/zt_budget.py → zt_budget.out (inputs scan_W12_D*.pkl, extra_walls_*.pkl from hc_extra.py) | `python3 zt_budget.py` |
| P11 look-elsewhere: switch Omega_Lambda and z_T for seven cosmic-field laws; group lead by law | paper3/switch/p11_laws.py → p11_laws.out | `python3 p11_laws.py` |
| Switch window in Omega_Lambda and time since the switch; H0 and the walls | paper3/switch/window_h0.py → window_h0.out; paper4/mw/zt_h0.py → zt_h0.out | `python3 window_h0.py`; `python3 zt_h0.py` (in paper4/mw) |
| Switch epoch from the exact barrier (Becker–Döring sum, P11 single-triangle D_H): z_T = 0.031 (Milky Way; 0.0316 at the exact P10 target), 0.029 / 0.037 / 0.041 (dwarf / group / cluster) | paper3/switch/switch_exact.py → switch_exact.out | `python3 switch_exact.py` |

## TC-LRIT IV: galactic dynamics
| Table or number | Script | Command |
|---|---|---|
| Matched SPARC comparison (chi2, BIC, subsamples) | shared/sparc_data/ic2.py, ic3.py; paper4/p4_bic.py | `python3 ic2.py tc` etc.; `python3 p4_bic.py` |
| a0 scan, cap scan, free bulge M/L | shared/sparc_data/ic3.py | `python3 ic3.py tc 1 1.0 all`; `LCAP=1.0 python3 ic3.py tc 1 1.0 all` |
| Milky Way walls and outer-mass fit for z_T = 0.031–0.070 | paper4/mw/zt58.py → zt58.out | `python3 zt58.py` |
| Switch window from the Milky Way outer mass in the wall model: Δχ² = 4 at z_T = 0.136, none below 0.005 (replaces the aperture window 0.021–0.068) | paper4/mw/zt_window.py → zt_window.out | `cd .work/rev6 && python3 zt_window.py` |
| Field-dwarf test of Proposition 4: seven isolated dwarfs (Kirby et al. 2014; HI from Putman et al. 2021) under TC alone, against satellites by luminosity | paper4/satellites/field_dwarfs.py → field_dwarfs.out | `python3 paper4/satellites/field_dwarfs.py` |
| Bounding mechanisms for all dwarfs: turnaround, hot boundary, Jacobi radius about the dominant giant; survivors and dispersions for 12 field dwarfs (two methods) | paper4/satellites/bounding.py → bounding.out | `python3 paper4/satellites/bounding.py` |
| Alternatives for faint dwarfs: switch timing by mass, post-switch mass loss, acceleration floor vs SPARC, deep-regime law variants, M*/L and binaries | paper4/satellites/dwarf_alternatives.py → dwarf_alternatives.out | `python3 paper4/satellites/dwarf_alternatives.py` |
| Halo adjustment: stellar-mass-halo-mass slope fitted jointly to satellites and field dwarfs (bounded and unbounded) | paper4/satellites/smhm_joint.py → smhm_joint.out | `python3 paper4/satellites/smhm_joint.py` |
| Halo model with log-normal scatter in M* at fixed M_peak (alpha 1.8, 2.4; sigma* 0-1 dex): satellites with survivors, field dwarfs Jacobi-bounded; quadrature check 7 vs 11 nodes | paper4/satellites/smhm_scatter.py, smhm_scatter_check.py → smhm_scatter.out | `python3 paper4/satellites/smhm_scatter.py 2.4` |
| Adopted dwarf model (alpha 2.4, scatter 0.6 dex, Jacobi boundary for every dwarf): satellites and 12 field dwarfs, survivor probabilities | paper4/satellites/adopted_dwarfs.py → adopted_dwarfs.out | `python3 paper4/satellites/adopted_dwarfs.py` |
| LCDM satellites and field dwarfs with the same halo model (fair comparison) | paper4/satellites/lcdm_scatter.py → lcdm_scatter.out | `python3 paper4/satellites/lcdm_scatter.py 2.4 0.6` |
| Population-dependent M*/L for star-forming field dwarfs; external-field variant of TC; TC against LCDM at 0 and 0.6 dex scatter | paper4/satellites/ml_efe.py → ml_efe.out | `python3 paper4/satellites/ml_efe.py EFE SIGMA` |
| NGC 147: main-body against tidal-tail photometry, rotation, orbit timing; full TC/LCDM comparison with main-body inputs | paper4/satellites/ngc147.py → ngc147.out; ml_efe.py (N147=mc or harris, ONLYPOP=1) → ml_efe_ngc147.out | `python3 paper4/satellites/ngc147.py` |
| Corrected comparison across 0-1 dex scatter: NGC 147/185 main-body photometry (McConnachie 2012; Harris et al. 2013 bracket), population M*/L for star-forming dwarfs, Eridanus II and And XXVIII counted once | paper4/satellites/ml_efe.py (CORR=mc or harris, ONLYPOP=1) → corrected_range.out | `CORR=mc ONLYPOP=1 python3 paper4/satellites/ml_efe.py 0 SIGMA` |
| TC-LRIT IV satellite fits and external-field table with main-body photometry for NGC 147 and NGC 185 (original runs reproduced: sat_local.out, jstats_orig.out) | paper4/satellites/sat_local_corr.py → sat_local_corr.out; jstats_corr.py → jstats_corr.out | `cd .work/emerge && python3 ../../paper4/satellites/sat_local_corr.py`; `python3 ../../paper4/satellites/jstats_corr.py adopted 0.862` |
| Satellites: survivors, outer-first test, 72 and 69 samples | paper4/satellites/sat_local.py | `cd .work/emerge && python3 ../../paper4/satellites/sat_local.py` |
| Why-now probability | paper4/whynow/whynow36.py → whynow36_0.031.out (and _0.070) | `python3 whynow36.py 0.031` (default 0.036) |
| Group lensing ratios, ring, edge shell | paper4/lens/wall_ratios.py → wall_ratios_0.037.out (group epoch), _0.035, _0.031, _0.070 | `python3 lens/wall_ratios.py 0.037` (from .work) |
| ΛCDM with tidally stripped subhalos (Peñarrubia et al. 2008 and Errani & Navarro 2021 tracks; pericentre = 1 or 0.5 × present distance; TC survivors stripped alike; isolated dwarfs never stripped), 0–1 dex, wide normalisation grid; unstripped baseline (NONE) and Harris bracket (TC-LRIT II Section 10 and Appendix C) | paper4/satellites/lcdm_strip.py → strip_runs/*.out, strip_runs/summary.out | `STRIP=P08 PERI=0.5 python3 paper4/satellites/lcdm_strip.py 0.6`; `strip_runs/run_all.sh` |
| TC-LRIT IV satellite table at the stellar-to-peak-mass slope of TC-LRIT II (2.4) and the original 1.8 | paper4/satellites/sat_local_slope.py → sat_local_slope24.out, sat_local_slope18.out | `cd .work/emerge && SLOPE=2.4 python3 ../../paper4/satellites/sat_local_slope.py` |
| P12 advance predictions (Tucana B, Pegasus W, Leo P) with a check on the measured faint dwarfs; two TC methods | paper4/satellites/p12_predictions.py → p12_predictions.out | `python3 paper4/satellites/p12_predictions.py` |
| TC-LRIT II Figures 3 (barrier) and 4 (dwarfs) | figures/make_figs.py II3, II4; data paper4/satellites/fig_dwarfs_data.py → fig_dwarfs_data.npz, .out | `python3 figures/make_figs.py II3 II4` |
| Milky Way outer-mass fit at z_T = 0.031 for a0 = 0.862 / 0.90 / 1.00 (TC-LRIT IV Section 5) | paper4/mw/zt031_a0.py → zt031_a0.out | `python3 paper4/mw/zt031_a0.py` |
| Dwarf wall bound below the dwarf switch (TC-LRIT IV Section 7) | paper4/lens/dwarf_walls.py → dwarf_walls.out | `python3 paper4/lens/dwarf_walls.py` |
| Lensing forecast at the switch epoch (z_T = 0.037 and Planck ±1σ), group counts from Sheth–Tormen and Tinker 2008, Monte Carlo check (TC-LRIT II Section 10, TC-LRIT IV Section 7) | paper4/lens/forecast_zt.py → forecast_zt.out; forecast_zt_table.py → forecast_zt_table.out (TC-LRIT IV table); epoch_checks.py → epoch_checks.out (shell fractions, slope, ratio across Planck ±1σ); forecast2.py at z_T = 0.062 → forecast2_zT0.062.out | `python3 lens/forecast_zt.py` (from .work) |
| Lensing forecast with LSS covariance | paper4/lens/forecast2.py (+ lss.py, forecast.py) | `python3 lens/forecast2.py` |
| ATLAS3D Jeans models | paper4/atlas3d/ | see scripts |
| DiskMass phantom geometry | paper4/diskmass/ | see scripts |
| BTFR step at 2.2 R_d | paper4/btfr_step.py, btfr_rad.py | `python3 btfr_rad.py` |

## Setup and paths
No script uses an absolute path. Each defines WORK as $TCLRIT_WORK if set, otherwise <repo>/.work, and
`./setup_paths.sh` builds that layout from the repository (symlinks into shared/, paper3/, paper4/).
Inputs not in this repository, needed only by the scripts named: external/a3d_raw (ATLAS3D stellar kinematics,
Cappellari et al. 2011) and external/mge_raw (ATLAS3D MGE parameters) for paper4/atlas3d/jam.py;
external/lowz/coma.py for shared/sparc_data/coma2.py; external/sent for shared/emerge/area.py;
external/qlat2.py for shared/sparc_data/latfit.py. setup_paths.sh reports any that are missing.

## Not reproducible from this archive
- The CLASS linear check of TC-LRIT I (author's runs).
- The original one-path switch barriers (z_T = 0.036): computed in an earlier session with crossover weights; scripts in shared/ do not reproduce them exactly.
- The pre-revision lensing ratios (0.46, stacked 0.76–0.88): superseded by paper4/lens/wall_ratios.py.

## Figures
All figures: `cd figures && python3 make_figs.py <ID>` (after `../setup_paths.sh`); they are written to `.work/figs`.

| Paper | Figure | ID | File |
|---|---|---|---|
| I | 1 dust-point tangent | I1 | I1_dust_point.png |
| I | 2 w(a) | I2 | I2_w_of_a.png |
| II | 1 bathtub filling (illustrative MW model, r_b ≈ 118 kpc) | II1 | II1_bathtub.png |
| II | 2 wall timeline | II2 | II2_wall_timeline.png |
| III | 1 barrier vs cluster size | III1 | III1_barrier.png |
| IV | 1 SPARC RAR and residuals | IV1 | IV1_sparc_rar.png |
| IV | 2 Milky Way enclosed mass | IV2 | IV2_mw_mass.png |
| IV | 3 lensing ratio and ring | IV3 | IV3_lensing_ring.png |

## Paper I revision (fluid validity, fragmentation barrier)
`python3 paper1/fluid_validity.py` → strong-coupling and higher-derivative lengths (Section 7 table), ghost-condensate threshold and timing, nucleation exponents for μ < 2/e (Section 4, Step 5 table). Output saved as paper1/fluid_validity.out.
Not reproducible: the patched-CLASS Planck run (fails validation at 0.6%; see paper1 notebook v3).
`python3 paper1/mu_selection.py` → bounds on |δμ|/μ (gravitational, and from droplet heating at late fragmentation), droplet densities D_s for μ < 2/e (Section 4, "Can μ be selected rather than tuned?").
`python3 paper1/mu_window.py` → droplet-branch window 4/e² ≤ μ ≤ 2/e, D_s, interior c_s², M, κ; wall-tension limits for route (a) (Section 4, "Removing the tuning").
`python3 paper1/droplet_N.py` → droplets of N charges with surface cost: interior D, energy per charge, N_min (Section 7 table; Appendix B).
`W=5 python3 paper1/vapour.py` → open-plate charge density and energy per charge (Appendix B, "What the charge is before it condenses").
`python3 paper1/open_band.py` → causal band of the dilute open plate, c_s² = 1 at D = 0.660 (Section 3 health table).
`python3 paper1/wall_empty.py` → wall cost closed|empty plate, s = 17.41 nats/column at D₀ (17.51 at 6e), W = 2–6 (Section 7, "The wall to empty plate").
`python3 paper1/wall_orient.py` → wall perpendicular to the rows: 16.2 nats/row = 18.7 per lattice spacing with closed bulk held closed (first block shows narrow strips relaxing to the open phase) (Section 7, "Orientation").
`python3 paper1/stability_bounds.py` (item 2 needs external/qlat2.py) → phase selection by ln Z (closed lead 4.16 nats at D₀, 7.78 at 6e), D_H coexistence at Ω_Λ = 0.407 (z ≈ 0.47), N_min for g = 0.5–2, merging rates, lensing ceiling N ≈ 2 × 10⁴⁵ (Sections 3 and 7).
`python3 paper1/checks_6_12.py` → D_m by strip width (3–7), incoherent-admixture table (Section 4, Step 3), gravitational decoherence estimate.
Figures I0 (phase diagram, Fig. 1) and I4 (droplet energy per charge, Fig. 4): `cd figures && python3 make_figs.py I0 I4`. Paper I figures are now numbered I0 = Fig. 1, I1 = Fig. 2, I2 = Fig. 3, I4 = Fig. 4.
`python3 paper1/gc_pheno.py` → (a) the closed-lattice ln Z is a sum of single-element terms for any varying D, so c₁ = 0 at tree level; (b) ghost-condensate scales L_c, T_c and entry redshift for loop-level c₁ (Section 7, "Higher-derivative terms" and "Ghost-condensate phenomenology").
`python3 paper1/uv_completion.py` → complex-scalar realization of C1: V(u) parametric, m = D*M = 5.03 GeV, vacuum V(0) = −P(D*), contact coupling g = 6/(μ²M²), a = 2.3 fm, σ/m = 0.148 (0.145 at 1458 km/s); loop estimates for item 4 (Section 4).
`python3 paper1/droplet_budget.py` → wall energy per charge of a droplet vs the flow kinetic energy at shell crossing; walls affordable only above N ≈ 10³⁰ (1000 km/s) to 10⁵⁹ (1 km/s) (Paper I Section 7, "Why bound droplets do not form"; wall cost and Figure A1 now in TC-LRIT III, Appendix A).
`python3 paper1/sigma_table.py` → σ/m of the scalar realization at each data set's velocity (dwarfs, groups, clusters, mergers) and under the three readings of C2 (Paper I Sections 6–7).
`cd paper1/smallscale && python3 lyman_alpha.py` → half-mode wavenumber k_hm and thermal-relic-equivalent mass vs δD/D₀; Lyman-α bounds δD/D₀ < 3.2 × 10⁻²² (3.1 keV) and < 4.1 × 10⁻²³ (5.7 keV) (Paper I Section 5).

## Paper I rebuild (2026-12-06, after the loss of the workspace)
The Paper I scripts written after this archive's MANIFEST date were lost and are rebuilt here from the paper's text
and the record of the session, each checked against the numbers in the current Paper I. Shared inputs are in
`paper1/params.py` (n_c/n_b = 0.795, m_c = 6.331 GeV, M = 776.3 MeV, kappa = 484.4, T_f = 376.1 GeV). Run from
`paper1/` after `../setup_paths.sh`; each writes the `.out` shown.
- `python3 crossover.py` → equilibrium through the crossover with the lattice v(T); checks 28/79, 12/37, 0.345; Section 6 table.
- `python3 crossover_scan.py` → crossover_scan.txt (n_c/n_b, sigma/m, lattice band vs T_D); plateau; sigma/m = 0.055 at T_D = 132 GeV.
- `python3 joint_fit.py`, `python3 andrade_rebuild.py` → two-quantile limits; Andrade et al. rebuilt (-1.086 +/- 0.138, eps 0.26).
- `python3 discrete_models.py` → Section 7 table and Appendix H rows (baseline with Adhikari et al., 15 terms); k = 3 at cluster speed.
- `python3 prior_lambda.py` → prior predictive and Bayes factor 535 (A/B/C agree); writes prior_lambda_grid.txt (run before data_update).
- `python3 ceiling_forecast.py` → clusters to exclude the ceiling (68/139, 26/53 without the ceiling's error); plateau separations (D).
- `python3 data_update.py` → BCG wobbles, groups (0.146, 3.6 sigma), variants with and without wobbles.
- `python3 sigma_vs_lambda.py`, `python3 counting_alternatives.py` → Lambda_T scales (132, 65, 55, 51, 9 TeV); the (k, c) family.
- `python3 kinetic_decoupling.py`, `python3 three_body.py`, `python3 relic_and_s.py`, `python3 s_sector.py`, `python3 s_nucleon.py`,
  `python3 transfer_pheno.py`, `python3 ol_lepton.py` → Sections 5-7, Appendices B and C.
- `python3 round15.py` (~3 min), `python3 round16.py` → what C3 sets; the counting family's evidence; velocity shape; ceiling error.
- `cd ../figures && python3 make_figs.py I5 I6` (Figures 5 and 4) and `python3 flow_I0.py` (Figure 1, a redrawn version).
Updated to the current parameters (previously m_c = 5.03 GeV): uv_completion, uncertainties, formation_form (rewritten for the closed
lattice), sigma_table, gc_pheno, droplet_budget, mu_window, mu_selection, fluid_validity, stability_bounds, checks_6_12, c2_coherence,
annihilation_channel, dimer_check. Superseded: sigma_forecast.py (by ceiling_forecast.py), dimer_check.py (by three_body.py),
c2_coherence.py (by transfer_pheno.py; its numbers still agree).

### Rebuild notes: where the rebuilt scripts do not reproduce the paper exactly
- Lattice band on the plateau: ACCEPTED (author's decision, 2026-12-06). The rebuilt variants in crossover.LATTICE_VARIANTS
  (T_c = 158-161 GeV, crossover width s = 0.006-0.025, v^2 scale 0.90-0.98, T* = 129.4-134.0 GeV) give +/- 0.0005 on the plateau
  (crossover_scan.out, 200 GeV) and a Figure 4 band of at most 1.0% (155 GeV). The paper's +/- 0.001 (lattice) and "at most 2%" are
  kept as conservative bounds that contain the rebuilt values; this rebuild is the record of the lattice systematic.
- Plateau separations in Section 7 ("about 85 clusters ... 125 ... 25"): not reproduced. The log-space method of the ceiling forecast
  gives 71 (freeze-out), 8-13 (60 GeV) and 2-7 (CDM at the floor); the original method is unknown.
- Three-body recombination: RESOLVED (2026-12-07). The gas leaves kinetic contact with the s bath at the bath's temperature,
  (g_s/106.75)^(1/3) = 0.67-0.79 of the photons' at T_kd = 40-120 MeV; the s bath is not thermalized with the Standard Model.
  three_body.py adopts this: bound fraction 7.0e-6 to 7.9e-5, Gamma/H <= 0.018, 2.5e-3 to 3.7e-2 without dissociation,
  dimers favoured below a bath temperature of 2.1-3.9 MeV, free streaming 7-12 pc, at most 0.07 keV per quantum, halos 5e-35
  (cluster core) and 2e-33 (dwarf) per Hubble time (two quanta bound per event). Checks: two integrators agree to 0.1% and the
  result converges in step number. The earlier quoted 4.3e-6-5.0e-5, Gamma/H <= 0.012, 3.3e-3 and 7e-35 are superseded;
  Paper I Appendix C, Section 5, Section 8 and the abstract were updated to these values.
- Ghost-condensate entry redshift (Appendix D): RESOLVED. gc_pheno.py had a hard-coded c_s^2 = 1e-47 today from an older formation
  model; with the current one, c_s^2 ~ dD/D0 = 4.46e-48, it gives z = 927 (c1 = 1/16 pi^2) and 5017 (c1 = 1), the paper's 930 and 5000.
  L_c = 0.8 km and T_c = 1.0 / 0.08 Myr agree.
- Plate energy at formation / radiation: 2.2e-12 (paper: 4e-12). kappa at the radiation-like point: 458 (paper 457).
- Strong-coupling lengths (Appendix F): 12 um and 45 m (paper: 10 um and 49 m). Neutron-star holonomy 6e-41 and GW phase 5e-41 per
  tick (paper: 3e-41 and 4e-41).
- Andrade et al. alone, freeze-out: Delta chi2 = 2.13 (paper 2.2). c = 4 at cluster speed with m_c = 6.33 GeV: 0.62 (paper 0.63, computed
  at m_c = 6.29 GeV). Radiative s mass: 0.05 GeV (paper: about 0.1 GeV). One-loop s bubbles: 3e-10 (paper: about 1e-9).
- Not rebuilt: TC-LRIT II-IV scripts written after the archive date (Paper II core.py, angmom.py and p2_deltaf.py read params.py in the
  lost version); stability_bounds.py item (2) needs external/qlat2.py.
- Transfer-operator charges (2026-12-07): `python3 paper1/charge_check.py` → the earlier Phi^2 (LH)^2 conserves D - L and breaks
  B - L - D; the corrected O_L = Phi*^2 (LH)^2/Lambda_T^3 + h.c. conserves D + L and B - L - D, as does Phi^2 (udd)^2 (D - B);
  the Weinberg operator changes B - L - D by two units; the nucleon-destruction process is Phi n -> Phi* nbar. The equilibrium code
  (crossover.py, conserved charge B - L - D) is unchanged. Paper I Sections 2, 6 and Appendix B corrected.
- Round 17 (2026-12-07): `python3 paper1/round17.py` (~1.5 min).
  (3) ADOPTED in Paper I (Section 6 "What C3 sets", Appendix A). Entropy released by s decays, F = 1.1-2.5:
      T_f = 376 F^(-1/3) = 364-277 GeV (kappa 469-357), same a_f and z_f (checked from the charge density alone);
      ceiling 0.0743-0.0737, top of the Lambda_T range 129-103 TeV, Bayes factor vs CDM 526-440.
  (4) COMPUTED, NOT ADOPTED in the paper (author's decision): with the distinguishable-particle 4 pi a^2 every transfer value
      halves; no transfer (0.079) would then be preferred over the plateau (0.036) by dchi2 = 4.4, and the marginalized Bayes
      factor against CDM would be 52. Paper I Appendix C instead gives five arguments for the per-pair 8 pi a^2.

## Round 18 (2026-12-07): referee items 5-8

- Item 6, posterior on Lambda_T (round18.py): P(T_D >= 160 GeV) = 0.72 posterior vs 26% prior; medians Lambda_T = 80 TeV
  (56-113), T_D = 207 GeV (135-311). Checked by Monte Carlo and from the paper's own evidences (0.266 x 530/0.37 / 530).
- Item 8, parameter count: text only (nuisance parameters Lambda_T, lambda_s, m_s, theta).
- Item 5, rate coefficient (round18.py, round18b.py): c = 1e-5 to 3e-3 (phase space by RAMBO and by recursion; thermal
  average by K1 quadrature and by Monte Carlo; chemical relaxation 0.61-1.52; Bose statistics 1.08). Lambda_T is the
  rate scale (Gamma_T = T^7/Lambda_T^6); operator scale Lambda_O = c^(1/6) Lambda_T = (0.15-0.38) Lambda_T. Appendix B
  collider weights and the condensate neutrino mass now use Lambda_O; the neutrino mass is evaluated below the crossover
  with the lattice v(T) (v = 0 at formation), peak 2e-4 to 3e-2 eV on the plateau.
- Item 7, s-dominated era (round18b.py, r18lib.py): linear perturbations in conformal Newtonian gauge with the decay,
  adiabatic initial conditions; reproduces Hu & Sugiyama delta_c = -9 ln(0.62 k tau) to 0.1% without s. Boost of the
  growing mode 0.91-1.06 except m_s = 2 GeV, tau = 1e-2 s: 1.8 at the cut-off (2.2 pressureless s, 1.4 with c_s^2 x 4).
  The Newtonian two-fluid estimate in round18.py (7b) is superseded: it depends on its starting conditions (4.9-11.6).
  A first version of r18lib.py had the wrong sign of the s pressure term; fixed before the quoted numbers.
- Open: effect of the item 7 boost on the residual annihilation signal (not yet assessed; paper unchanged on this).
- Item 7 follow-up, residual annihilation today (annihilation_today.py): <sigma v>_eff = 2r/(1+r)^2 sigma v = 2.7e-27
  and 7.1e-28 cm^3/s for 3.5 and 5 x canonical; reproduces relic_and_s.py's CMB injection (2.14e-28, 5.61e-29), so the
  halo rate and the CMB check agree. At 6.3 GeV the CMB is the strongest limit on the total cross-section (Leane et al.
  2018); cascade final states weaken dwarf and positron limits further (Elor et al. 2016). Margin: CMB factor 1.5-5.7.
  Not computed: the model's own cascade photon/positron spectra; the muon-channel positrons (< 3 GeV) lie in the
  solar-modulated range. Appendix C sentence replaced ("no detectable annihilation signal" -> margins above).

## Round 19 (2026-12-07): the relic s population (referee item 1)
- kinetic_decoupling.py used s in chemical equilibrium (Boltzmann-suppressed below T_dark ~ m_s), against Appendix C's
  fixed s number. kd_relic.py, kd_relic_b.py, kd_relic_c.py (with r18lib.gr_run_joint) redo the history:
  - n_s/s = 6.6e-3 (m_s 0.5), 5.4e-3 (1), 3.8e-3 (2 GeV), not the relativistic 7.8e-3; instantaneous and Boltzmann
    freeze-out agree to 13% (the Boltzmann solve must start near freeze-out: started at rate ~1e9 H it stalls).
  - Phi stays coupled to s until s decays: gamma/H ~ 1e6-1e7 at 60 MeV; T_kd = 7.2-8.1 MeV (tau 1e-3 s), 2.4-2.9 MeV
    (1e-2 s); Chapman-Cowling and Monte Carlo drag agree to 10-20%.
  - Cut-off 2e-5 to 4e-3 M_sun (k 5e4-9e5 h/Mpc), horizon mass at T_kd and Phi free streaming; w 5e-5-4e-3 at T_kd,
    2e-17-2e-16 at a = 1e-4, 2e-19-2e-18 at recombination.
  - F = 1.1-1.8 (instantaneous and integrated agree to 2%); exact round17 calculation at F = 1.11, 1.82: T_f 308-363 GeV,
    kappa 397-468, ceiling 0.0740-0.0743, Lambda_T top 112-128 TeV, B vs CDM 475-525.
  - Three-body bound fraction 5e-7 to 1.0e-4 (two integrators agree), Gamma/H <= 0.024; kicked quanta 6-23 pc.
  - Growth through the s era 0.97-1.09 on all scales above the cut-off (joint and separate fluids agree; a match at
    a = 150 a_dec for k = 0.1 gave 1.24, unconverged). Supersedes round 18's boost of 1.8-2.2.
  Paper I updated (abstract, Sections 2, 4, 5, 6, 8, Appendices A, C, status and code tables).
- Open: relic_and_s.py's dark-bath temperature omits the Phi Phi* -> ss heating (3 dof -> 1); with it r_inf rises
  ~7x and the CMB margin at 3.5-5 x canonical falls below 1 (rinf_check.py, m_s = 0.5 GeV; heated-bath limit and an
  analytic freeze-out estimate agree). Not yet in the paper; minimum sigma v pending.

## Round 19, continued (2026-12-07): the heated dark bath and the CMB (resolves the open item above)
- relic_and_s.py's dark bath, T (g_s/106.75)^(1/3), omits the Phi Phi* -> ss heating; kinetic_decoupling.Td includes it.
  rinf_check.py: three temperature maps (1 relic_and_s, 2 mu_s = 0, 3 s number fixed below its freeze-out, the adopted
  one); heated-bath limit matches (3 g_s/106.75)^(1/3) exactly; analytic freeze-out gives the same ~7x rise in r_inf.
  The map (td3_*.npy) satisfies both defining equations to ~1e-12 above a few MeV.
- rinf_scan.py / rinf_check.freeze3: minimum sigma v for the CMB (f_eff 0.5): 7.1, 9.1, 12.2 x canonical at m_s = 0.5,
  1, 2 GeV (lambda_s >= 0.0122, 0.0138, 0.0163); exact and interpolated T_dark agree to 0.1-14%; Y and ln Y forms to 1e-4;
  the old map reproduces r_inf = 1.33e-2. Solver notes: storing every step ran to >3 GB (parallel runs killed silently),
  so only the final value is kept; the piecewise-linear map stalls LSODA above ~10x canonical at m_s = 2 GeV, hence freeze3.
  relic_and_s.py's r_inf values (2.5-5 x canonical) are superseded.
- r19d.py: knock-ons at lambda_s = 0.012-0.020: n_s/s 6.6, 5.3, 3.8e-3 (unchanged); F 1.12-1.79, T_f 310-362 GeV,
  kappa 399-467, ceiling 0.0740-0.0743, Lambda_T top 113-128 TeV, B 477-524 (exact round17 calculation); T_kd 2.6-7.9 MeV;
  three-body 3e-7 to 6e-5; sigma_N 2e-57 to 3e-49 cm^2 (neutrino fog ~1e-45 near 6 GeV); radiative s mass 0.06-0.07 GeV
  (resolves the 0.05 vs 0.1 rebuild discrepancy); |da/a| < 4e-5; one-loop ~2e-9.
  Paper I updated (Sections 6, 7, Appendices A, C, code table).

## Round 19, referee item 4 (2026-12-07): Lambda_O notation
- Paper I: O_L and Phi^2(udd)^2 written with the operator scale Lambda_O (C2 row, Section 6); Lambda_T labelled the rate
  scale (Section 6 table, Appendix B table, Figure 4 caption and axis); Appendix B collider weights with Lambda_O, and
  sigma_N ~ m_N^(2n-2)/Lambda_O^(2n) noted as evaluated at c = 1 (own coefficients c_n, computed only for O_L, raise it).
- figures/make_figs.py I6: top-axis label "rate scale Lambda_T (TeV)"; figures/I6_sigma_TD.png regenerated (curve unchanged).

## Round 19, referee item 3, Option A (2026-12-07): headline numbers with the s-decay dilution
- paper1/optionA/run_optionA.sh reruns prior_lambda.py, data_update.py, round15.py and the Lambda_T posterior with
  T_f = T_f0 F^(-1/3) at F = 1.12 and 1.79 (z_f unchanged). Results (F = 1.79 / 1.12): Lambda_T top 112.5 / 128.2 TeV;
  B vs CDM 477 / 524 (three methods within 1%); floors 0.03, 0.003: 10.4-11.4, (0.98-1.08)e4; no correlations
  (6.2-7.1)e3; without Andrade 1.5; prior median 0.032-0.034, P(>= 0.055) 0.28-0.32, plateau 0.21-0.25; ceiling
  0.0740-0.0743; <L>/L_plateau 0.33-0.37; posterior P(T_D >= 160) 0.66-0.71 (prior 0.22-0.26), Lambda_T median 74-79 TeV
  (54-110), T_D 188-203 GeV (128-301); floors 0.64-0.71, without Andrade 0.26-0.30; k marginalized 478-490; family
  162-166 (164-180 at k = 6); BCG variant 159-172. Top table row T_D = T_f = 310-362 GeV: n_c/n_b 0.799-0.800,
  m_c 6.29-6.30. The posterior script reproduces 0.72 at the undiluted T_f = 376 GeV.
- Paper I updated: abstract (Lambda_T 65-128 TeV; Bayes factor about 500, 480-520 across F, 10 to 1e4 across floors),
  Sections 1, 2, 6, 7, 8, Appendices A and B, status table; kappa stated as 399-467 with the dilution (485 without).

## Round 19, referee item 2 (2026-12-07): reproducibility
- Step 1, discrepancies: plate energy/radiation 2.2e-12 (formation_form.py; analytic 2.1e-12; 2.5-4.7e-12 with the
  s-decay dilution); strong coupling 12 um (recombination, small-scale bound) and 49 m (today, formation model) once
  fluid_validity.py takes c_s^2 = dD/D0 = 4.46e-48 from params (was 1e-47); neutron-star holonomy 1.5e-40 with the exact
  tidal term 2GM/(c^2 r^3) (checks_6_12.py; g/r gives 6e-41), GW 5e-41; Andrade-alone freeze-out 2.1; plateau forecasts
  from ceiling_forecast.py (D). tests.py formation-model w0 = 2.23e-48 (was 5e-48); Appendix F formation-model w column
  2e-36, 9e-38, 3e-39, 7e-47, 2e-48; figures/make_figs.py I2 (Figure 6) uses a_f = 1/(1+z_f) from params (was 2.8e-16,
  z_f = 3.6e15). Radiative s mass and one-loop shift were resolved in round 19 (r19d.py).
- Step 2: requirements.txt and environment.yml (Python 3.13, numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2; CLASS
  optional). external/qlat2.py stays missing: it serves only stability_bounds.py item (2), a TC-LRIT II calculation that
  the script skips cleanly and Paper I does not cite (Paper I uses item (1)).
- Step 3 (fresh clone): paper1/reproduce.py reruns every Paper I output and figure and compares it with the committed
  copy. Fixed on the way: figures/make_figs.py I4 read droplet_N.py from .work/p1rev, which setup_paths.sh never built
  (now from paper1/); rinf_check.py hung on its CMB search, so its committed output had been cut after 4 lines (search
  removed, it is done by rinf_scan.py and rinf_scan_exact.py); stability_bounds.out held an absolute path; the
  hand-written rinf_scan_2.0_exact.out is now made by rinf_scan_exact.py; rinf_scan.py prints no timings and checks its
  saved map by the residual of the entropy equation. Result at 06c130c: 78 of 78 outputs identical (71 text outputs
  byte for byte from 63 analysis scripts, 7 figures from make_figs.py and flow_I0.py, byte- or pixel-identical).
- Release: repository github.com/rmiles43/tc-lrit-pipeline, MIT licence (LICENSE, README.md, .zenodo.json).

## Referee round 2 (2026-12-07): earlier work, the Higgs portal and references (Paper I items 2-4)
- `python3 paper1/bkl_check.py` -> bkl_check.out: Appendix C's three-body integrator run on Braaten, Kang & Laha's
  benchmark (m = 19 GeV, a = 17 fm) with their approximations reproduces their Eq. (5.16) to 5% (5.19e-7 against 4.96e-7);
  with g_*s-consistent densities, dark temperature and H the benchmark gives 1.5e-5 (30x; a freeze-out estimate gives 31x);
  Paper I's quanta with BKL's rate bind 9e-8-2e-5 (5e-7-1.0e-4 with Appendix C's rate, as kd_relic_b.py (6)).
- `python3 paper1/higgs_portal.py` -> higgs_portal.out: sigma_N = 1.675e-40 lambda_HPhi^2 cm^2 and
  Gamma(h -> Phi Phi*) = 9.59 lambda_HPhi^2 GeV (each two ways); lambda_HPhi < 3.9e-3 (XENONnT, 6 GeV) and < 7.1e-3
  (ATLAS BR_inv < 0.107); the s sector's tree-level lambda_eff = 3.7e-9-3.9e-5 reproduces Appendix C's sigma_N; one loop <= 2e-12.
- Paper I text: Section 5 (universal regime, prior work), Appendix C (comparison with BKL, larger clusters), Section 7
  (Higgs portal), P3 row (Wissner-Gross 2026, Theorem 13.1), eleven references added. These scripts are not in tag v2026.12.07.
- `python3 paper1/ns_window.py` -> ns_window.out (item 1, neutron stars): capture in three forms (agree to 0.1%), collapse
  for non-interacting bosons at N_BEC + N_ch = 3.0e36 (Kaup) or 4.4e36 ((M_Pl/m)^2), local 0.3-0.4 GeV/cm^3:
  sigma_N < 3.8-7.3e-51 cm^2 (Kouvaris & Tinyakov 2011: 1.3e-50 at 6.33 GeV); adopted 5.1e-51 (0.3 GeV/cm^3, Kaup).
  Window top at lambda_s = 0.020: 3.7e-7 (0.5 GeV), 5.4e-7 (0.6), 7.3e-7 (0.7), 9.6e-7 (0.8), 1e-6 above; lifetime floor
  reproduces 1.6e-7 / 7e-8. Globular-cluster cores at 1e3 GeV/cm^3 would close m_s < ~1 GeV (not adopted).
  `paper1/ns_capture.py`: the first capture estimate (three forms). Paper I text: Section 6, Appendix C, Section 7.
- `python3 paper1/s_era_growth.py` -> s_era_growth.out (item 5): the s-era growth solvers of kd_relic_b.py (7) run down to
  k = 0.01 (aH)_dec (1.5e3 h/Mpc): modes entering after the decays are unchanged within the +/-3% matching spread
  (0.975-1.043, matched at two epochs); (aH)_dec = 4.7e5 h/Mpc (tau = 1e-3 s), 1.5e5 h/Mpc (1e-2 s). Paper I: Appendix C
  ("The s population"), abstract parenthesis (item 6), Introduction (TC-LRIT described), Erickcek & Sigurdson 2011 added.

## Referee round 3 (2026-12-07)
- `python3 paper1/droplet_smin.py` -> droplet_smin.out (item 3): bound droplets against the wall cost s. Exact minimisation (A),
  linearised expansion eps = (5/4)[(4/3)C]^(3/5) ~ s^(3/5) N^(-1/5) (B) and droplet_budget.py's fit rescaled (C).
  A reproduces droplet_budget.out (8.4 GeV and 69 MeV per charge at N = 1e4, 1e14); A and B agree at large N.
  At s = 17.41 walls are affordable above 2.8e30 (clusters) and 2.8e60 (first microhalos) charges (fit: 2e30, 5e59);
  N_need ~ s^3; first-microhalo droplets stay above the lensing ceiling 1.8e45 for s >= 1.5e-4 nats (A, B; 2.7e-4 by C);
  at s = 2 nats (P9 weak form) N_need = 4e57. Paper I: Appendix C and Section 5 (3e30, 3e60, independence of TC-LRIT III).
- Item 1 (no new script): Section 7 "Which systems hold quanta", from TC-LRIT II (z_T, hot-bounded centrals r_conv
  45-120 kpc, f_surv 0.75-0.91) and the samples (Newman et al. 2015 groups <z> = 0.36; Newman et al. 2013 clusters
  z = 0.19-0.31; Gastaldello et al. 2007 groups, kT 1-3 keV, z <= 0.08).
- Item 2: falsification test 4 rewritten (mass 6.2-10.9 GeV from the Section 6 table; portal cap 8.4e-45 cm^2 from
  higgs_portal.out, lambda_HPhi < 7.1e-3).
- Item 4 (cut-off and w): `paper1/kd_relic.py` step (4) defined T_eff as a closure inside a loop, so every case used the
  last case's p2, a_x (m_s = 2 GeV, B); fixed by binding them as defaults. T_kd (step 3) unchanged; step (4) w and the
  free-streaming numbers now per case: w at T_kd 5e-6-7e-4, a = 1e-4 2e-18-3e-17, recombination 2e-20-4e-19 (text had
  5e-5-4e-3, 2e-17-2e-16, 2e-19-2e-18). kd_relic_b.out and r19d.out are unchanged by the fix.
  `python3 paper1/w_check.py` -> w_check.out: the same w from kd_relic_b's dark temperature (agrees).
  `python3 paper1/cutoff_check.py` -> cutoff_check.out: linear-GR growth with the quanta held to s (r18lib) halves only at
  k = 2.6-7.0e6 h/Mpc (stable when matched twice as late); no damping at the horizon at T_kd (5e4-1.4e5 h/Mpc); the cut-off
  is free streaming, k_fs = 2.1-8.8e5 (quanta after T_kd; closed form within 10%) and 1.6-4.2e5 with the s gas before
  T_kd (kd_relic.py (4), fixed). Paper I: k = 2e5-9e5 h/Mpc in Section 6 and test 1; w values in Sections 2, 4, 6, 8, App. C.

## Planck-fit notebook v3.1 (2026-12-09)
- The Colab check (paper1_results.json, 2026-12-09) gave plate vs LCDM TT 6.6e-3, EE 6.8e-3, and failed at log10 a_f >= -7.
  Cause: CLASS treats only its own `cdm` as dark matter. (1) HyRec's matter density (`Omega0_nfsm`, background.c) left out
  the fluid: x_e off by 0.57%, TT/EE by 0.7%; an unpatched plain w = 0 fluid shows the same offset. (2) The matter density
  for the initial conditions and their synchronous-to-Newtonian transformation (perturbations.c) left it out: 0.25% at low l.
  (3) Before formation the plate is radiation-like, which trips CLASS's tol_initial_Omega_r = 1e-4 at log10 a_f >= -7.
- Fixes in the notebook's patch cell (active for the plate, wa_fld > 999, and for a plain w = 0 fluid used as the control):
  the fluid in Omega0_nfsm; in rho_m at the initial time (rho_r before formation); CDM's adiabatic initial conditions for
  the matter-like plate; in delta_tot for the gauge transformation; two guards relaxed. Plate runs set
  tol_initial_Omega_r = 0.5. LOG10AF_PHYS = -15.68 (z_f = 4.8e15); install cell added; ini/plate wa_fld = 1015.68.
- Validation (CLASS 9c8c7f6, 2026-12-05): plate vs plain w = 0 fluid <= 2.7e-6 (the plate code); fluid vs LCDM 1e-6
  without the massive neutrino; with it TT 5.0e-4, EE 1.25e-3, zero below l ~ 350 and of random sign above, unchanged by
  precision settings and by gauge (synchronous gives the same), and present or absent between physically identical setups
  (log10 a_f = -10: 2e-6; -12: 5e-4): CLASS sampling noise (changing perturbations_sampling_stepsize alone moves LCDM by
  1.1e-3). Estimated Delta chi2 (TT/TE/EE, l 30-2500, Planck-like noise 33/70 uK-arcmin, 7 arcmin, f_sky 0.6):
  0.018 (cosmic-variance limit 0.23); the original patch 4.6 (62). Fixed-cosmology scan, same estimate, no lensing or BAO:
  0.02 up to log10 a_f = -7, 0.00 at -6, 2.7 at -5.5, 34 at -5, 2.7e3 at -4.5 (a preview, not the fit).
- The check cell is now a gate: it stops unless plate vs plain fluid < 1e-5 and the estimated Delta chi2 < 0.1.
- v3.2 (same day): the fit cells are resumable. Results go to Google Drive (MyDrive/tc_lrit_paper1/paper1_results.json);
  rerunning a fit cell skips fits already finished (errors are retried; a change of likelihoods starts fresh). The
  minimiser stops at 1500 evaluations (was 3000); `n_evals` is recorded per fit. Tested with a stand-in fit and a
  simulated interruption: 4 fits saved, the rerun ran only the remaining 6.
- v3.3 (2026-12-11): run v1 (paper1_results_v1.json, Colab) gave Delta chi2 (TC physical - LCDM) = +0.002, but fits that
  are physically the same as the physical a_f (-9, -7, -6, a_f free) spread from -1.7 to +3.6 in chi2: minimiser noise
  (Cobaya bobyqa rhoend 0.05, one start), so its 95% bound (-5.61; -5.73 with the best fit as reference) was not reliable.
  A later file (v3) reused the v1 fits with the -5.5 and -4.75 points dropped (bound -5.67); not a new run.
  v3.3: every fit starts near the v1 LCDM best fit (Gaussian, about half the Planck 1-sigma), best_of 3, rhoend 0.005,
  max_evals 2000; grid -7, -6, -5.75, -5.5, -5.25, -5, -4.75 (no free-a_f fit); results in paper1_results_v3.json.
  The fit code is one setup cell (run_all_fits) used both in the notebook and by a background process (Cells A, B).
  Each fit records provenance, start time, run time, evaluations; the Results cell ignores entries without the v3.3 tag
  or shorter than 1 minute, reports the minimiser noise (spread of LCDM, TC physical and -7; want < 0.5) and the 95%
  bound by linear and sqrt(Delta chi2) interpolation. Tested with a stand-in Cobaya: interrupted and resumed run, the
  background path, v1-style entries refitted, 0-minute entries refused, known crossing (-5.5) recovered by both methods.
- Run v3 (notebook v3.3, Colab CPU runtime, 2026-12-11 16:45-19:28 UTC, 9 fits of 15-22 min, best of 3 starts):
  paper1/planck_fit/paper1_results_v3.json and paper1_profile_v3.png (the plot as made in Colab; its axis labels show
  raw TeX). profile_check.py recomputes from the file: all 9 fits carry the v3.3 provenance; stored chi2 = likelihoods
  + A_planck Gaussian prior - 28.23 (uniform priors). Physical vs LCDM: Delta chi2 -0.020 (likelihoods), +1.423 with the
  A_planck prior (A_planck 1.0034 vs 1.0015). Minimiser noise (spread of LCDM, physical, -7, -6): 1.58 (1.44 likelihoods
  only), above the 0.5 target. The Delta chi2 = 4 crossing lies between grid points -5.5 and -5.25 for the lowest and the
  highest of those fits as reference and both chi2 definitions; interpolated -5.41 to -5.31 (linear and sqrt);
  conservative 95% bound log10 a_f < -5.3, w0 = a_f^3/4 < 3.1e-17; physical value 10.4 decades inside. Cross-check:
  profiled Delta chi2 below the fixed-parameter estimate at -5.5 (1.66 <= 2.7) and -5 (12.4 <= 34.1); the rise comes from
  high-l plik (+13.7 at -5). paper1_results_v1.json (run v1, before v3.3) is kept for the record only.
- σ8 (Appendix F validation table): `cd paper1/planck_fit && python3 sigma8_check.py` -> sigma8_check.out. From the z = 0
  transfer functions (class_out/*_tk.dat; densities from the background files in class_out/densities_z0.json): 0.81225 in
  both models (all matter with the 0.06 eV neutrino; plate/LCDM - 1 = -1.3e-7). CLASS's own matter sum omits the fluid,
  so it prints 0.791 for the plate; the method reproduces CLASS's LCDM sigma8 (0.812097) to 2e-4.
- Figure 7 (Appendix F): `cd figures && python3 make_figs.py I7` -> I7_planck_profile.png, the profile from
  paper1/planck_fit/paper1_results_v3.json (likelihoods + A_planck prior, against the lowest of the fits identical to
  LCDM; noise band; bound band -5.41 to -5.31).
- Release v2026.12.11 (commit 352452e; Zenodo doi:10.5281/zenodo.25105646): Paper I with the direct Planck 2018 + DESI DR2
  fit (Appendix F, Figure 7). Fresh-clone reproduce.py: 88 of 88 identical (80 text outputs from 73 commands, i.e. 74
  Paper I scripts; 8 figures), 1177 s. Paper I code paragraph and the cover letter cite this tag and DOI.


## Fitted stellar-to-halo scatter (Paper II Section 10 and Appendix C, referee point 1)
| Result | Script | Output |
|---|---|---|
| Scatter sigma fitted with A, both models; profiles; exact-quadrature fixed-sigma rows; checks (A) 7-node Hermite, (C) Simpson 4x, (D) 2000 direct quantiles | `paper4/satellites/fit_scatter.py` (`STRIP=NONE PERI=1.0`) | `fit_scatter_NONE_1.0.out` |
| Same, stripped subhalos (P08, EN21; pericentre 1.0, 0.5) | `paper4/satellites/fit_scatter_runs.sh` | `fit_scatter_{P08,EN21}_{1.0,0.5}.out` |
| Sensitivity: scatter plus fractional error floor | `paper4/satellites/fit_scatter_floor.py` | `fit_scatter_floor_*.out` |
| Fixed-sigma rows with the faint isolated subtotal; Harris NGC 147 variant (`CORR=harris`) | `paper4/satellites/fit_scatter_faint.py` | `fit_scatter_faint.out` |
Tables `fit_scatter_tab_*.npz` are regenerated on first run (about 1.5 min each).
| Advance predictions of P12 at each model's fitted normalisation and scatter (FIT=floor adopted, FIT=scatter alternative); 2000-quantile convergence check | `paper4/satellites/p12_predictions_fit.py` | `p12_predictions_fit.out`, `p12_predictions_fit_check2000.out` |

## Physical noise model (Paper II Section 10 and Appendix C, referee point A2)
| Result | Script | Output |
|---|---|---|
| ELVES growing scatter (slope 2.39), binaries, Pace et al. 2022 tidal cut, Jeans or Wolf estimator; variants | `paper4/satellites/fit_noise.py` (env EST, BIN, CUT, SCAT, MMIN, FLOOR, SBFIX, ALPHA) | `fit_noise_*.out` (adopted: `fit_noise_E_jeans_bin_cut.out`) |
| Validation: reproduces fit_scatter.py at constant scatter | `fit_noise.py` (EST=jeans BIN=0 CUT=none SCAT=free) | `fit_noise_validate.out` |
| Direct check of the adopted fit: 1000 halo masses per galaxy, predict() directly, no table | `paper4/satellites/fit_noise_check.py` | `fit_noise_check.out` |
| Advance predictions under the adopted model (FIT=elves) | `paper4/satellites/p12_predictions_fit.py` | `p12_predictions_elves.out` |
Wolf tables `fit_noise_tab_wolf.npz` are regenerated on first run.
| Rotation support of the isolated dwarfs (Wheeler et al. 2017 v_rot, ln B_rot > 1 or > 3, k = 1/3 or 1/2) and IC 1613 excluded (sensitivity) | `fit_noise.py` (env ROT, ROTK, EXCL) | `fit_noise_R_*.out` |
| Direct checks of those | `fit_noise_check.py` (env ROT, EXCL) | `fit_noise_check_rot1.out`, `fit_noise_check_noIC1613.out` |
| Figure 4 at the adopted model (data; direct-quantile check of the medians) | `paper4/satellites/fig_dwarfs_adopted.py`; `figures/make_figs.py II4` | `fig_dwarfs_adopted.npz`, `.out`; `figures/II4_dwarfs.png` |
| Sample size for the P12 test at 3 sigma (2 KL by integration and Monte Carlo) | `paper4/satellites/a5_sample_size.py` | `a5_sample_size.out` |
| Leo P HI rotation against both models (TC law and deep-MOND bound) | `paper4/satellites/leoP_hi.py` | `leoP_hi.out` |
| Rotation rule applied to every dwarf (ROTALL=1; satellites from the same Wheeler et al. table) and one shared binary dispersion | `paper4/satellites/fit_shared.py` (with fit_noise.py env) | `fit_shared_*.out` |
| Table splits for Section 11; Wolf estimator under the adopted rules | `paper4/satellites/table_splits.py`; `fit_shared.py` (EST=wolf) | `table_splits.out`; `fit_shared_all_wolf.out` |
| Direct checks | `fit_noise_check.py` (ROTALL) | `fit_noise_check_rotall.out`, `fit_noise_check_rotall_noIC1613.out` |
| Advance predictions, sample size, Leo P HI and Figure 4 at the adopted model (rotation of every dwarf, shared sigma_b) | `p12_predictions_fit.py` (FIT=adopted), `a5_sample_size.py`, `leoP_hi.py`, `fig_dwarfs_adopted.py` | `p12_predictions_adopted.out`, `a5_sample_size.out`, `leoP_hi.out`, `fig_dwarfs_adopted.out` |
| Aperture-limited dispersions (1, 2, 3 R_e and global; isotropic projection) and fits under the adopted rules | `paper4/satellites/fit_noise.py` (EST=ap1/ap2/ap3/apinf), `fit_shared.py` | `fit_shared_ap*.out` (apinf reproduces jeans exactly) |
| Kirby comparison with population mass-to-light ratios | `paper4/satellites/kirby_pop.py` | `kirby_pop.out` |
| Milky Way walls with V = 0.971 and 0.979 v_f (two seeds; fit) | `paper4/mw/walls_v097.py` | `walls_v097.out` |
| Per-galaxy apertures (Fornax, Leo I, NGC 147/185, Draco, VV 124 whole; And II 2.34 R_e; DEIMOS single-mask 5.15' for IC 1613, NGC 6822, Cas III, And VII, XXI, XXV); upper bound; without IC 1613 | `fit_noise.py` (EST=apgal, APGAL), `fit_shared.py`; ranking `ap_rank.py` | `fit_shared_apgal*.out`, `ap_rank.out` |
| Table splits at per-galaxy apertures | `table_splits.py` (EST=apgal) | `table_splits_apgal.out` |
| Independent check: Abel projection over the aperture, direct halo sampling | `fit_noise_check.py` (APGAL) | `fit_noise_check_apgal.out` |
| Feedback cores in the Lambda-CDM baseline: coreNFW (Read et al. 2016) for the gas-rich star-forming isolated dwarfs, DC14 (Di Cintio et al. 2014) for every dwarf; TC with the same cores (CORETC=1); without IC 1613 | `paper4/satellites/cores.py`, `fit_noise.py` (CORE, CORETC), `fit_shared.py`; per-galaxy `core_diag.py`; direct check `fit_noise_check.py` (CORE) | `fit_shared_apgal_{cnfw,dc14,cnfw_tc,cnfw_noIC1613,dc14_noIC1613}.out`, `core_diag.out`, `fit_noise_check_apgal_{cnfw,dc14}.out` |
| Group-lensing forecast with miscentring, two-halo term, n(z)-averaged Sigma_crit, photo-z and shear calibration, lens peculiar velocities; mass-conserving bin-averaged projection of the wall shell (replaces the grid-dependent point projection); linearised Monte Carlo check | `paper4/lens/forecast_sys.py`; Paper IV table `forecast_sys_table.py`; Planck ±1σ epochs and 400-stack Monte Carlo `forecast_sys_epochs.py` (all from .work) | `paper4/lens/forecast_sys.out`, `forecast_sys_table.out`, `forecast_sys_epochs.out` |
| Dwarf comparison marginalised over analysis choices (estimator, ΛCDM halo profile, rotation weight and threshold; 36 fits) with stated priors, prior-weighted and likelihood-marginalised | `paper4/satellites/syst_marg.py`, `syst_marg_summary.py` | `syst_marg_runs.json`, `syst_marg_summary.out` |
| Absolute goodness of fit of both models (posterior-predictive Monte Carlo and exact convolution; per-galaxy PIT) | `paper4/satellites/gof_dwarfs.py` (tag '' or _cnfw) | `gof_dwarfs.out`, `gof_dwarfs_cnfw.out` |
| Covariant checks: tensor modes on FRW (numerical Einstein tensor vs analytic), anisotropic-stress bound on c_T, solar-system PPN and local phantom density, perihelion by orbit integration | `paper2/covariant/tensor_ppn.py` | `paper2/covariant/tensor_ppn.out` |
| Intrinsic scatter fitted and shared by both models (about the prediction, SCATINT=pred; on the observed dispersion, SCATINT=obs), with the shared binary dispersion; without IC 1613; direct-sampling check (FSC) | `paper4/satellites/fit_shared_scat.py`, `fit_noise.py` (SCATINT), `fit_noise_check.py` (FSC) | `fit_shared_scat_apgal_{pred,obs,pred_noIC1613}.out`, `fit_noise_check_apgal_scat.out` |
| Predictions (Tucana B, Pegasus W, Leo P; observable with binaries and intrinsic scatter), sample size, Leo P HI and Figure 4 at the adopted model with intrinsic scatter; random-draw check of the observable columns | `p12_predictions_fit.py` (FIT=scat), `p12_obs_check.py`, `table_splits_scat.py`, `a5_sample_size.py` (FIT=scat), `leoP_hi.py` (FIT=scat), `fig_dwarfs_adopted.py`, `figures/make_figs.py II4` | `p12_predictions_scat.out`, `p12_obs_check.out`, `table_splits_scat.out`, `a5_sample_size_scat.out`, `leoP_hi_scat.out`, `fig_dwarfs_adopted.out`, `figures/II4_dwarfs.png` |
| Analysis-choice marginalisation with the intrinsic scatter (36 fits); goodness of fit with it; per-galaxy drivers and leave-one-out | `syst_marg.py` (MARG_SCRIPT=fit_shared_scat.py), `syst_marg_summary.py` (MARG_FILE), `gof_dwarfs.py _scat`, `scat_drivers.py` | `syst_marg_scat_runs.json`, `syst_marg_scat_summary.out`, `gof_dwarfs_scat.out`, `scat_drivers.out` |
| Figure 5 (stacked ΔΣ, current and Stage IV, errors with systematics) and the lensing pre-registration (frozen predictions per slice, bins, cuts, nuisance priors, covariances) | `paper4/lens/fig_prereg.py` (from .work) | `figures/II5_lensing.png`, `prereg/lensing_prereg.json`, `paper4/lens/fig_prereg.out` |
| Combined evidence table, TC against ΛCDM, for this paper's data | `paper2/evidence/evidence_table.py` | `paper2/evidence/evidence_table.out` |
| Dwarf variant table, without and with the shared intrinsic scatter | `paper4/satellites/variant_table.py` | `paper4/satellites/variant_table.out` |
| Intrinsic scatter judged against simulations: Delta(-2 ln L) at fixed f; likelihood marginalised over f (APOSTLE, FIRE and log-uniform priors), profile and full-integration methods | `paper4/satellites/scat_prior.py` | `scat_prior.out` |
| Lensing forecast with halo-to-halo scatter, concentration nuisance, misclassified groups, dilution and alignments; covariance-method check | `paper4/lens/forecast_sys2.py` (SURVEY=current|stage4, run from .work) | `forecast_sys2_current.out`, `forecast_sys2_stage4.out` |
| Group-lensing significance for the X-ray-classifiable subsample (eRASS1 S/N ≥ 3 and ≥ 5; 4× exposure for Stage IV); full systematics forecast rerun with the group count scaled, and √N scaling as a check (TC-LRIT II Section 10, referee point A3) | paper4/lens/forecast_classifiable.py → forecast_classifiable_current.out, forecast_classifiable_stage4.out | `cd .work; SURVEY=current python3 lens/forecast_classifiable.py` (about 5 min per row) |
| eRASS1 feasibility of classifying gas-poor groups (two luminosity methods; r500 and r2500; 1x and 4x exposure) | `paper4/lens/erass_feasibility.py` | `erass_feasibility.out` |
| Milky Way outer mass with correlated DESI errors (generalised chi^2; one DESI point at a time) | `paper4/mw/mw_cov.py` | `mw_cov.out` |
| Dwarf pre-registration (advance predictions, scoring rule, sample sizes) | `prereg/make_dwarf_prereg.py` | `prereg/dwarf_prereg.json` |
| Figure 5 (stacked ΔΣ and ratio to ΛCDM) from the frozen pre-registration | `paper4/lens/fig5_plot.py` (reads `prereg/lensing_prereg.json` from `fig_prereg.py`) | `figures/II5_lensing.png` |
| Companion note: readings motivated by Chain Theory (cited by TC-LRIT II, Section 7) | `notes/chain_theory_readings.md` | — |
