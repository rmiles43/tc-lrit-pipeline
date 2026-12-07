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
| Patched-CLASS Planck + DESI fit (pending validation) | paper1/Paper1_Planck_fit_v3.ipynb, ini/ | Colab |
| CLASS check with w = cs2 = 0 (TT 3.4e-4 etc.) | paper1/ini/fluid0_2018_newtonian.ini, lcdm_2018_newtonian.ini, compare.py | run CLASS on both .ini files, then `python3 compare.py` (see its docstring) |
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
| Switch shape entropy and z_T = 0.058 (0.054–0.068) | paper3/p3_switch_entropy.py | `python3 p3_switch_entropy.py` |

## TC-LRIT IV: galactic dynamics
| Table or number | Script | Command |
|---|---|---|
| Matched SPARC comparison (chi2, BIC, subsamples) | shared/sparc_data/ic2.py, ic3.py; paper4/p4_bic.py | `python3 ic2.py tc` etc.; `python3 p4_bic.py` |
| a0 scan, cap scan, free bulge M/L | shared/sparc_data/ic3.py | `python3 ic3.py tc 1 1.0 all`; `LCAP=1.0 python3 ic3.py tc 1 1.0 all` |
| Milky Way walls and outer-mass fit for z_T = 0.036–0.067 | paper4/mw/zt58.py | `python3 zt58.py` |
| Satellites: survivors, outer-first test, 72 and 69 samples | paper4/satellites/sat_local.py | `cd .work/emerge && python3 ../../paper4/satellites/sat_local.py` |
| Why-now probability | paper4/whynow/whynow36.py | edit z_T, `python3 whynow36.py` |
| Group lensing ratios, ring, edge shell | paper4/lens/wall_ratios.py | `python3 lens/wall_ratios.py 0.062` |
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
