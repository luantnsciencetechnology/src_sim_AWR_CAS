"""Specification of every checked number of the paper (paper/main.tex and paper/SM.tex) and where it is produced.

Run `python expected/spec.py` to (re)write expected/paper_numbers.json.  Each entry:
  where    tex file:line of the number (line numbers of the version this package was built against)
  text     the number exactly as printed; value = float(text) (percent numbers are given in percent)
  tol      half a unit of the last printed digit, unless stated (`tol=` in the row); "about" numbers get a wider tol
  src      Q:<key>               recomputed by `run_all.py --quick` (src/chainsideways/paper_quick.py)
           E:<file>|<expr>       recomputed by `run_all.py --quick` (chainsideways.experiments e1..e8, quick grids)
           F:<file>|<expr>       produced by a script of `run_all.py --full`; --compare reads results/full/<file>
                                 if present, otherwise the stored output in results_reference/full/<file>
           T:<file>|<regex>      as F, for a text output; first group of the regex
  expr     python expression in J (the loaded JSON), np, mn = min, mx = max
Qualitative statements (orderings such as "parent at all three depths") and pure input parameters are not listed.
"""
import json, os, re

ROWS = r"""
# ----------------------------------------------------------------------------- abstract, introduction
main:110 | 15.3 | Q:blindR_nu1_b1
main:110 | 16 | Q:MR_blind_eta0.01_excess_pct
main:110 | 5 | Q:MR_eta0.01_b10_gain_pct
main:110 | 7 | Q:MR_eta0.01_b5_gain_pct
main:143 | 15.26 | Q:blindR_nu1_b1
main:143 | 16 | Q:MR_blind_eta0.01_excess_pct
main:143 | 2.7 | Q:MR_blind_eta0.01_halfwidth_cm
main:154 | 5 | Q:MR_eta0.01_b10_gain_pct
main:143 | 7 | Q:MR_eta0.01_b5_gain_pct
main:154 | 0 | Q:MR_eta0.01_gain_pct_bge20_max | tol=0.05
main:154 | 0 | Q:MA_dge1e-4_gain_pct_max | tol=0.05
main:143 | 0.93 | F:identifiability_ci_nitrif.json+identifiability_ci_disp.json|mn(min(v['unknown']['coverage_wald_q'], v['unknown']['coverage_wald_dk']) for v in J.values())
main:143 | 0.99 | F:identifiability_ci_nitrif.json+identifiability_ci_disp.json|mx(max(v['unknown']['coverage_wald_q'], v['unknown']['coverage_wald_dk']) for v in J.values())
main:143 | 1.80 | F:identifiability_ci_disp.json|J['disp b=50 eta=0.01']['unknown']['median_len_wald_q_log']
main:143 | 0.30 | F:identifiability_ci_disp.json|J['disp b=50 eta=0.01']['known']['median_len_wald_q_log']
main:143 | 6 | F:identifiability_ci_disp.json|J['disp b=50 eta=0.01']['unknown']['median_len_wald_q_log']/J['disp b=50 eta=0.01']['known']['median_len_wald_q_log'] | tol=0.5 | written "six times"
# ----------------------------------------------------------------------------- model, noise models
main:173 | 0.30 | F:misspecification.json|mn(v['B_inf'] for k, v in J.items() if k.startswith('(b)'))
main:173 | 0.47 | F:misspecification.json|mx(v['B_inf'] for k, v in J.items() if k.startswith('(b)'))
main:205 | 15.26 | Q:blindR_nu1_b1
main:205 | 0.71 | Q:r_parent_b1
main:205 | 0.055 | Q:r_daughter_b1
main:205 | 13 | Q:abs_noise_ratio_b1 | tol=0.5 | "about 13 times smaller"
main:205 | 1.4 | Q:MA_eta_parent_pct_b1
main:205 | 18 | Q:MA_eta_daughter_pct_b1
# ----------------------------------------------------------------------------- symbol (Lemma 1/2)
main:263 | 7e-35 | T:symbol_bruteforce.txt|max rel\. diff closed formula vs brute force[^:]*: ([0-9.e+-]+) | tol=1e-35 | upper bound: "7e-35 or better"
main:263 | 5.9e-3 | F:E1_full.json|J['fv_l1_vs_fourier'][0][2]
main:263 | 2.4e-3 | F:E1_full.json|J['fv_l1_vs_fourier'][1][2]
main:263 | 9.1e-4 | F:E1_full.json|J['fv_l1_vs_fourier'][2][2]
main:263 | 5.9e-3 | E:E1.json|J['fv_l1_vs_fourier'][0][2]
main:263 | 2.4e-3 | E:E1.json|J['fv_l1_vs_fourier'][1][2]
# ----------------------------------------------------------------------------- stability (Sec. 4)
main:344 | 0.97 | Q:twolayer_e1_over_e2_d1e-08
main:344 | 1.35 | Q:twolayer_e1_over_e2_d1e-16
main:344 | 1.67 | Q:twolayer_e1_over_e2_d1e-30
main:344 | 2.30 | Q:twolayer_asym_ratio
main:344 | 1.13 | Q:twolayer_over_asym_d1e-30_min
main:344 | 1.8 | Q:twolayer_over_asym_d1e-30_max | over nu = 1 and 0.8 and both channels (nu = 1 alone: 1.13--1.56)
main:371 | 0.91969 | Q:F_dirichlet
main:371 | 0.56057 | F:causal_class.json|J['floor_conv'][-1]['pos']
main:371 | 0.99 | F:causal_class.json|mn(r['LB_causal']/r['noncausal'] for k in J if k.startswith('b=') for r in J[k] if r['d'] >= 1e-4) | lower end of e_c in [0.99e, e]
main:371 | 0.6 | F:causal_class.json|mn(r['LB_pos']/r['noncausal'] for k in J if k.startswith('b=') for r in J[k] if r['d'] >= 1e-4) | tol=0.1 | "e_+ >~ 0.6 e"
main:371 | 14.7 | Q:period_dirichlet_h
# ----------------------------------------------------------------------------- results: computation
main:432 | 1.5e-4 | F:flux_fig3.json|mx((r['both']-r['both_low'])/r['both'] for rows in J['gain'].values() for r in rows) | tol=5e-6
main:432 | 315 | F:flux_fig3.json|sum(len(rows) for rows in J['gain'].values()) | tol=0
main:432 | 4e-10 | F:prior_sensitivity.json|mx(r['both']-r['both_low'] for rows in J['gain'].values() for r in rows) | tol=0 | upper bound: absolute width at most 4e-10
main:432 | 8e-9 | F:prior_sensitivity.json|mx((r['both']-r['both_low'])/r['both'] for rows in J['gain'].values() for r in rows) | tol=0 | upper bound: relative width at most 8e-9
main:432 | 0.585 | F:lp_failure_demo.json|J[1]['U']['value'] | HiGHS illustration (negative result), not a reported optimal error
main:432 | 0.582 | F:lp_failure_demo.json|J[2]['U']['value'] | HiGHS illustration (negative result)
main:432 | 0.556 | F:lp_failure_demo.json|J[1]['certified'][1]
main:432 | 0.405 | F:lp_failure_demo.json|J[2]['certified'][1]
# ----------------------------------------------------------------------------- blind depths
main:435 | 15.259 | Q:blindR_nu1_b1
main:435 | 30.650 | Q:blindR_nu1_b2
main:435 | 46.040 | Q:blindR_nu1_b3
main:435 | 0.42558 | Q:blindR_nu1_w1
main:435 | 0.42625 | Q:blindR_nu1_w2
main:435 | 0.42648 | Q:blindR_nu1_w3
main:435 | 14.76 | Q:period_flux_h | 2 pi / 0.42558
main:435 | 15.391 | Q:blindD_nu1_b1
main:435 | 15.391 | Q:blindD_nu1_b2/2
main:435 | 0.426927 | Q:blindD_nu1_w0
main:435 | 0.13123 | F:robin_inlet.json|-J['1.0']['predicted_shift']
main:435 | 0.13123 | Q:blindR_nu1_shift3 | tol=3e-4 | finite-n shift (n = 3) approaches the limit
main:435 | 22.30 | Q:blindD_nu0.9_b1
main:435 | 31.577 | Q:blindD_nu0.8_b1
main:435 | 58.09 | Q:blindD_nu0.6_b1
main:435 | 31.419 | Q:blindR_nu0.8_b1
main:435 | 31.5774 | Q:blindD_nu0.8_tau0.1_b1
main:435 | 31.5774 | Q:blindD_nu0.8_tau1_b1
main:435 | 31.5774 | Q:blindD_nu0.8_tau10_b1
main:435 | 0.08572 | Q:blindD_nu0.8_tau0.1_w0
main:435 | 0.15244 | Q:blindD_nu0.8_tau1_w0
main:435 | 0.27107 | Q:blindD_nu0.8_tau10_w0
main:437 | 0.3 | F:rates_and_blind_zone.json|mx(abs(r['shift']) for rows in J['two_layer_robin'].values() for r in rows) | upper bound "at most 0.3 cm"
main:437 | 1 | F:rates_and_blind_zone.json|100*mx(abs(r['shift'])/r['bD'] for rows in J['two_layer_robin'].values() for r in rows) | tol=0 | upper bound "less than 1 %"
main:437 | 5.521 | Q:blind_layer1only_a5_b
main:437 | 10.162 | Q:blind_layer1only_a10_b
main:437 | 17.605 | Q:blind_layer1only_a15_b
main:437 | 20.718 | Q:blind_layer1only_a20_b
main:437 | 25.212 | Q:blind_layer1only_a25_b
main:437 | 1 | Q:blind_layer1only_a10_n | tol=0 | "exactly one blind depth"
main:447 | 35.168 | Q:blind2_A_dirichlet_b1
main:448 | 34.869 | Q:blind2_A_flux_b1
main:449 | 24.284 | Q:blind2_B_dirichlet_b1
main:450 | 24.146 | Q:blind2_B_flux_b1
main:447 | 35.168 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[0][0]['bD']
main:447 | 52.380 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[0][1]['bD']
main:447 | 69.088 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[0][2]['bD']
main:447 | 85.437 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[0][3]['bD']
main:447 | 101.54 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[0][4]['bD']
main:447 | 117.48 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[0][5]['bD']
main:448 | 34.869 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[0][0]['bR']
main:448 | 52.268 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[0][1]['bR']
main:448 | 69.070 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[0][2]['bR']
main:448 | 85.468 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[0][3]['bR']
main:448 | 101.598 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[0][4]['bR']
main:448 | 117.547 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[0][5]['bR']
main:449 | 24.284 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[1][0]['bD']
main:449 | 40.080 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[1][1]['bD']
main:449 | 55.713 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[1][2]['bD']
main:449 | 71.262 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[1][3]['bD']
main:449 | 86.763 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[1][4]['bD']
main:450 | 24.146 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[1][0]['bR']
main:450 | 39.993 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[1][1]['bR']
main:450 | 55.652 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[1][2]['bR']
main:450 | 71.216 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[1][3]['bR']
main:450 | 86.727 | F:rates_and_blind_zone.json|list(J['two_layer_robin'].values())[1][4]['bR']
# ----------------------------------------------------------------------------- cost of a blind depth (Fig. 2b)
main:455 | 15.26 | Q:blindR_nu1_b1
main:455 | 0.924 | Q:MR_blind_eta0.01_e_b1
main:455 | 0.798 | Q:MR_blind_eta0.01_eref
main:455 | 15.8 | Q:MR_blind_eta0.01_excess_pct
main:455 | 2.7 | Q:MR_blind_eta0.01_halfwidth_cm
main:455 | 1.4 | Q:MR_blind_eta0.01_halfwidth_cm/2
main:455 | 8 | F:rates_and_blind_zone.json|J['mr_robin']['rows'][2]['width_5pct'] | tol=0.5 | "about 8 cm"
main:455 | 25 | Q:MR_blind_eta0.005_excess_pct
main:455 | 1.4 | Q:MR_blind_eta0.005_halfwidth_cm
main:455 | 44 | Q:MR_blind_eta0.001_excess_pct
main:455 | 0.3 | Q:MR_blind_eta0.001_halfwidth_cm
main:455 | 1 | F:rates_and_blind_zone.json|100*J['mr_robin']['rows'][0]['excess'] | tol=0 | upper bound "below 1 %" at 5 % noise
main:455 | 5.3186e-4 | Q:cb_dirichlet | tol=5e-9
main:455 | 1 | F:prior_sensitivity.json|100*([r['edau_b1']/r['eref']-1 for r in J['band']['beta=1,tc=1'] if r['d'] == 1e-2][0]) | tol=0 | upper bound "below 1 %" (MA, 1e-2)
main:455 | 5 | F:prior_sensitivity.json|100*([r['edau_b1']/r['eref']-1 for r in J['band']['beta=1,tc=1'] if r['d'] == 1e-3][0])
main:455 | 37 | F:prior_sensitivity.json|100*([r['edau_b1']/r['eref']-1 for r in J['band']['beta=1,tc=1'] if r['d'] == 1e-4][0])
main:455 | 1.05 | F:near_blind_band_local.json|mn(r['ratio'] for r in J['1.0'])
main:455 | 1.14 | F:near_blind_band_local.json|mx(r['ratio'] for r in J['1.0'])
main:455 | 4.4 | F:near_blind_band_local.json|[r['width'] for r in J['1.0'] if r['delta'] == 1e-3][0]
main:455 | 0.54 | F:near_blind_band_local.json|[r['width'] for r in J['1.0'] if r['delta'] == 1e-4][0]
main:455 | 8 | F:prior_sensitivity.json|100*mx(r['edau_b1']/r['eref']-1 for k in J['band'] if k.endswith('tc=0.1') for r in J['band'][k]) | tol=0.5 | upper bound "at most 8 %" (all priors with t_c = 0.1 h, Dirichlet)
main:455 | 4 | F:prior_sensitivity.json|100*mx(r['edau_b1']/r['eref']-1 for r in J['band']['beta=1,tc=0.1']) | tol=0.5 | upper bound "4 % for beta = 1"
# ----------------------------------------------------------------------------- channel comparison (Fig. 3)
main:465 | 7.2 | Q:MR_eta0.01_b5_gain_pct
main:465 | 5.45 | Q:MR_eta0.01_b10_gain_pct
main:465 | 2.7 | Q:MR_eta0.01_bb1_gain_pct
main:465 | 0 | Q:MR_eta0.01_gain_pct_bge20_max | tol=0.05
main:465 | 1.4 | Q:MR_eta0.05_gain_pct_max
main:465 | 0.93 | Q:MR_eta0.01_b5_dau_over_par
main:465 | 0.95 | Q:MR_eta0.01_b10_dau_over_par
main:465 | 25 | Q:abs_noise_ratio_b5 | tol=0.5 | "about 25 ... times smaller" at 5 cm
main:465 | 16 | Q:abs_noise_ratio_b10 | tol=0.5 | "about ... 16 times smaller" at 10 cm
main:465 | 0 | Q:MA_dge1e-4_gain_pct_max | tol=0.05
main:465 | 1.08 | Q:MA_d0.01_dau_over_par_min
main:465 | 1.47 | Q:MA_d0.01_dau_over_par_max
main:465 | 1.01 | Q:MA_d0.0001_dau_over_par_min
main:465 | 1.38 | Q:MA_d0.0001_dau_over_par_max
main:465 | 0 | F:flux_fig3.json|100*mx(r['gain'] for rows in J['gain'].values() for r in rows if r['d'] >= 1e-4) | tol=0.05 | all nine priors
main:467 | 2.3 | F:flux_fig3.json|100*mn(mx(r['gain'] for r in rows if r['d'] <= 1e-5) for rows in J['gain'].values()) | range of the gain at delta <= 1e-5 over the priors
main:467 | 37 | F:flux_fig3.json|100*mx(r['gain'] for rows in J['gain'].values() for r in rows if r['d'] <= 1e-5)
main:467 | 0.9995 | Q:F_flux_prior_max | tol=1e-4
main:467 | 0.052 | Q:F_flux_prior_min
main:467 | 0.31447 | Q:cert_b1_both_low_d1e-09
main:467 | 0.31450 | Q:cert_b1_both_up_d1e-09
main:467 | 0 | Q:cert_b1_gain_pct_d0.001 | tol=0.05
main:467 | 7.9 | Q:cert_b1_gain_pct_d1e-05
main:467 | 18.9 | Q:cert_b1_gain_pct_d1e-07
main:467 | 25.2 | Q:cert_b1_gain_pct_d1e-09
main:472 | 1.5e-4 | Q:cert_b1_max_rel_gap | tol=0 | upper bound (largest relative gap)
main:475 | 79 | Q:koc_from_log190 | tol=0.5
main:475 | 4.0 | E:E8.json|J['nitrification_nu1']['parent_delta0.001'][int(np.argmin(np.abs(np.array(J['nitrification_nu1']['omega'])-2.45)))]
main:475 | 8.5 | E:E8.json|J['nitrification_nu1']['parent_delta1e-06'][int(np.argmin(np.abs(np.array(J['nitrification_nu1']['omega'])-2.45)))]
main:475 | 0 | E:E8.json|J['nitrification_nu1']['daughter_delta0.001'][int(np.argmin(np.abs(np.array(J['nitrification_nu1']['omega'])-2.45)))] | tol=0.05
main:475 | 9.5 | E:E8.json|J['nitrification_nu1']['daughter_delta1e-06'][int(np.argmin(np.abs(np.array(J['nitrification_nu1']['omega'])-2.45)))]
main:475 | 2.45 | E:E8.json|J['nitrification_nu1']['omega'][int(np.argmin(np.abs(np.array(J['nitrification_nu1']['omega'])-2.45)))]
# ----------------------------------------------------------------------------- chemical clock (Table tab:clock)
main:478 | 150 | F:identifiability_ci_nitrif.json|J['vG b=50 eta=0.01']['unknown']['nrep_wald'] | tol=0
main:478 | 40 | F:identifiability_ci_nitrif.json|J['vG b=50 eta=0.01']['unknown']['nrep_prof'] | tol=0
main:488 | 0.95 | F:identifiability_ci_nitrif.json|J['vG b=50 eta=0.01']['unknown']['coverage_wald_q']
main:488 | 0.97 | F:identifiability_ci_nitrif.json|J['vG b=50 eta=0.01']['unknown']['coverage_wald_dk']
main:488 | 0.17 | F:identifiability_ci_nitrif.json|J['vG b=50 eta=0.01']['unknown']['median_len_wald_q_log'] | tol=0.01 | two decimals; varies by up to 0.002 between BLAS kernels
main:488 | 11 | F:identifiability_ci_nitrif.json|J['vG b=50 eta=0.01']['unknown']['median_len_prof_log'][0] | tol=0.5 | whole log units
main:488 | 12 | F:identifiability_ci_nitrif.json|J['vG b=50 eta=0.01']['unknown']['median_len_prof_log'][2] | tol=0.5 | whole log units
main:489 | 0.93 | F:identifiability_ci_nitrif.json|J['vG b=50 eta=0.01']['known']['coverage_wald_q']
main:489 | 0.96 | F:identifiability_ci_nitrif.json|J['vG b=50 eta=0.01']['known']['coverage_wald_dk']
main:489 | 0.16 | F:identifiability_ci_nitrif.json|J['vG b=50 eta=0.01']['known']['median_len_wald_q_log'] | tol=0.01 | two decimals; varies by up to 0.002 between BLAS kernels
main:489 | 0.01 | F:identifiability_ci_nitrif.json|J['vG b=50 eta=0.01']['known']['median_len_prof_log'][0]
main:489 | 0.16 | F:identifiability_ci_nitrif.json|J['vG b=50 eta=0.01']['known']['median_len_prof_log'][2]
main:490 | 0.99 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.01']['unknown']['coverage_wald_q']
main:490 | 0.98 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.01']['unknown']['coverage_wald_dk']
main:490 | 0.15 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.01']['unknown']['median_len_wald_q_log'] | tol=0.01 | two decimals; varies by up to 0.002 between BLAS kernels
main:490 | 9 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.01']['unknown']['median_len_prof_log'][0] | tol=0.5 | whole log units
main:490 | 14 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.01']['unknown']['median_len_prof_log'][2] | tol=0.5 | whole log units
main:491 | 0.97 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.01']['known']['coverage_wald_q']
main:491 | 0.98 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.01']['known']['coverage_wald_dk']
main:491 | 0.14 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.01']['known']['median_len_wald_q_log'] | tol=0.01 | two decimals; varies by up to 0.002 between BLAS kernels
main:491 | 0.00 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.01']['known']['median_len_prof_log'][0]
main:491 | 0.15 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.01']['known']['median_len_prof_log'][2]
main:492 | 0.94 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.05']['unknown']['coverage_wald_q']
main:492 | 0.93 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.05']['unknown']['coverage_wald_dk']
main:492 | 0.73 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.05']['unknown']['median_len_wald_q_log'] | tol=0.01 | two decimals; varies by up to 0.002 between BLAS kernels
main:492 | 10 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.05']['unknown']['median_len_prof_log'][0] | tol=0.5 | whole log units
main:492 | 15 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.05']['unknown']['median_len_prof_log'][2] | tol=0.5 | whole log units
main:493 | 0.97 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.05']['known']['coverage_wald_q']
main:493 | 0.95 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.05']['known']['coverage_wald_dk']
main:493 | 0.72 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.05']['known']['median_len_wald_q_log'] | tol=0.01 | two decimals; varies by up to 0.002 between BLAS kernels
main:493 | 0.01 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.05']['known']['median_len_prof_log'][0]
main:493 | 0.75 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.05']['known']['median_len_prof_log'][2]
main:494 | 0.95 | F:identifiability_ci_disp.json|J['disp b=50 eta=0.01']['unknown']['coverage_wald_q']
main:494 | 0.95 | F:identifiability_ci_disp.json|J['disp b=50 eta=0.01']['unknown']['coverage_wald_dk']
main:494 | 1.80 | F:identifiability_ci_disp.json|J['disp b=50 eta=0.01']['unknown']['median_len_wald_q_log'] | tol=0.01 | two decimals; varies by up to 0.002 between BLAS kernels
main:494 | 5 | F:identifiability_ci_disp.json|J['disp b=50 eta=0.01']['unknown']['median_len_prof_log'][0] | tol=0.5 | whole log units
main:494 | 7 | F:identifiability_ci_disp.json|J['disp b=50 eta=0.01']['unknown']['median_len_prof_log'][2] | tol=0.5 | whole log units
main:495 | 0.92 | F:identifiability_ci_disp.json|J['disp b=50 eta=0.01']['known']['coverage_wald_q']
main:495 | 0.94 | F:identifiability_ci_disp.json|J['disp b=50 eta=0.01']['known']['coverage_wald_dk']
main:495 | 0.30 | F:identifiability_ci_disp.json|J['disp b=50 eta=0.01']['known']['median_len_wald_q_log'] | tol=0.01 | two decimals; varies by up to 0.002 between BLAS kernels
main:495 | 0.01 | F:identifiability_ci_disp.json|J['disp b=50 eta=0.01']['known']['median_len_prof_log'][0]
main:495 | 0.30 | F:identifiability_ci_disp.json|J['disp b=50 eta=0.01']['known']['median_len_prof_log'][2]
main:496 | 0.96 | F:identifiability_ci_disp.json|J['disp b=200 eta=0.01']['unknown']['coverage_wald_q']
main:496 | 0.97 | F:identifiability_ci_disp.json|J['disp b=200 eta=0.01']['unknown']['coverage_wald_dk']
main:496 | 0.30 | F:identifiability_ci_disp.json|J['disp b=200 eta=0.01']['unknown']['median_len_wald_q_log'] | tol=0.01 | two decimals; varies by up to 0.002 between BLAS kernels
main:496 | 10 | F:identifiability_ci_disp.json|J['disp b=200 eta=0.01']['unknown']['median_len_prof_log'][0] | tol=0.5 | whole log units
main:496 | 16 | F:identifiability_ci_disp.json|J['disp b=200 eta=0.01']['unknown']['median_len_prof_log'][2] | tol=0.5 | whole log units
main:497 | 0.95 | F:identifiability_ci_disp.json|J['disp b=200 eta=0.01']['known']['coverage_wald_q']
main:497 | 0.94 | F:identifiability_ci_disp.json|J['disp b=200 eta=0.01']['known']['coverage_wald_dk']
main:497 | 0.25 | F:identifiability_ci_disp.json|J['disp b=200 eta=0.01']['known']['median_len_wald_q_log'] | tol=0.01 | two decimals; varies by up to 0.002 between BLAS kernels
main:497 | 0.00 | F:identifiability_ci_disp.json|J['disp b=200 eta=0.01']['known']['median_len_prof_log'][0]
main:497 | 0.25 | F:identifiability_ci_disp.json|J['disp b=200 eta=0.01']['known']['median_len_prof_log'][2]
main:502 | 0.93 | F:identifiability_ci_nitrif.json+identifiability_ci_disp.json|mn(min(v['unknown']['coverage_wald_q'], v['unknown']['coverage_wald_dk']) for v in J.values())
main:502 | 0.99 | F:identifiability_ci_nitrif.json+identifiability_ci_disp.json|mx(max(v['unknown']['coverage_wald_q'], v['unknown']['coverage_wald_dk']) for v in J.values())
main:502 | 0.15 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.01']['unknown']['median_len_wald_q_log']
main:502 | 0.14 | F:identifiability_ci_nitrif.json|J['vG b=200 eta=0.01']['known']['median_len_wald_q_log']
main:502 | 5 | F:identifiability_ci_nitrif.json+identifiability_ci_disp.json|mn(v['unknown']['median_len_prof_log'][i] for v in J.values() for i in (0, 2))
main:502 | 16 | F:identifiability_ci_nitrif.json+identifiability_ci_disp.json|mx(v['unknown']['median_len_prof_log'][i] for v in J.values() for i in (0, 2))
main:502 | 13 | F:identifiability_ci_disp.json|float(np.exp(J['disp b=50 eta=0.01']['unknown']['median_len_prof_log'][0]/2)) | "about a factor 13 on either side"
main:502 | 0.22 | F:identifiability_ci_nitrif_allfreq.json+identifiability_ci_disp_allfreq.json|mn(v['unknown']['coverage_wald_q'] for k, v in J.items() if 'eta=0.01' in k) | tol=0.0101 | 1 % noise cases; 0.22 with the SkylakeX kernel, 0.23 with the Haswell kernel
main:502 | 0.69 | F:identifiability_ci_nitrif_allfreq.json+identifiability_ci_disp_allfreq.json|mx(v['unknown']['coverage_wald_q'] for k, v in J.items() if 'eta=0.01' in k)
main:502 | 0.85 | F:identifiability_ci_nitrif.json+identifiability_ci_disp.json|mn(c for v in J.values() for c in v['known']['coverage_wald'] + v['known']['coverage_prof']) | "coverage 0.85--0.98" (known input; Wald and profile)
main:502 | 1.00 | F:identifiability_ci_nitrif.json+identifiability_ci_disp.json|mx(c for v in J.values() for c in v['known']['coverage_wald'] + v['known']['coverage_prof'])
# ----------------------------------------------------------------------------- misspecification (Fig. 4, Sec. 6.5)
main:505 | 2.59 | Q:fig4a_ep_d0.01
main:505 | 3.71 | Q:fig4a_ep_d0.001
main:505 | 6.04 | Q:fig4a_ep_d0.0001
main:505 | 0.86 | Q:fig4a_e0_d0.01
main:505 | 0.79 | Q:fig4a_e0_d0.001
main:505 | 0.73 | Q:fig4a_e0_d0.0001
main:505 | 1.62 | Q:fig4a_em_d0.01
main:505 | 1.5 | Q:MA_eta_parent_pct_b20
main:505 | 1.05 | E:E6.json|J['nitrif_nu0.8_b20'][0]['R+30%']
main:505 | 1.58 | Q:fig4a_em_kRk_d0.01
main:505 | 1.57 | Q:fig4a_em_kRk_d0.0001
main:505 | 1.57 | Q:fig4a_em_kRk_d1e-08
main:505 | 2.63 | Q:fig4a_ep_kRk_d0.01
main:505 | 6.25 | Q:fig4a_ep_kRk_d0.0001
main:505 | 57.7 | Q:fig4a_ep_kRk_d1e-08
main:505 | 1.62 | Q:fig4a_em_d0.01
main:505 | 1.61 | Q:fig4a_em_d0.0001
main:505 | 1.61 | Q:fig4a_em_d1e-08
main:505 | 2.59 | Q:fig4a_ep_d0.01
main:505 | 6.04 | Q:fig4a_ep_d0.0001
main:505 | 55.7 | Q:fig4a_ep_d1e-08
main:505 | 4 | Q:propK_max_change_pct | tol=0 | upper bound "change by at most 4 %"
main:507 | 1.73 | Q:fig4b_Da3_kap+30_d0.0001_ratio
main:507 | 2.39 | Q:fig4b_Da3_kap+30_d1e-08_ratio
main:507 | 1.04 | Q:fig4b_Da2_kap+30_d0.0001_ratio
main:507 | 1.42 | Q:fig4b_Da2_kap+30_d1e-08_ratio
main:507 | 0.1 | Q:fig4b_Da1_max_effect_pct | tol=0.05 | upper bound "at most 0.1 %"
main:507 | 1 | Q:dirichlet_vs_flux_parent_max_change_pct | tol=0.5 | "about 1 %"
main:507 | 5 | F:misspecification.json|mn(J[k]['B_inf'] for k in ('(a) R1(layer1)+30%, daughter channel', '(a) R1(layer2)+30%, daughter channel')) | tol=0.5 | "5--14E"
main:507 | 14 | F:misspecification.json|mx(J[k]['B_inf'] for k in ('(a) R1(layer1)+30%, daughter channel', '(a) R1(layer2)+30%, daughter channel')) | tol=0.5
main:507 | 0.485 | E:E6.json|[r['e_mis'] for r in J['daughter_nitrif_nu1_b10'] if r['pert'] == 'kap2+30%' and r['delta'] == 1e-8][0]
main:507 | 0.262 | E:E6.json|[r['e_opt'] for r in J['daughter_nitrif_nu1_b10'] if r['pert'] == 'kap2+30%' and r['delta'] == 1e-8][0]
main:507 | 3.25 | E:E6.json|[r['e_mis'] for r in J['daughter_nitrif_nu1_b10'] if r['pert'] == 'R2-30%' and r['delta'] == 1e-8][0]
main:507 | 5.05 | E:E6.json|[r['e_mis'] for r in J['daughter_nitrif_nu1_b10'] if r['pert'] == 'R1+30%' and r['delta'] == 1e-8][0]
main:507 | 72 | F:kd_coupling_outlet.json|100*mx(J['kd_coupling'][k.replace('R only (kappa fixed)', 'R and kappa=R k')]['Binf']/J['kd_coupling'][k]['Binf']-1 for k in J['kd_coupling'] if 'daughter' in k and 'kappa fixed' in k) | tol=0.5 | largest change of the daughter B_inf when kappa = R k
main:507 | -30 | F:kd_coupling_outlet.json|100*mn(J['kd_coupling'][k.replace('R only (kappa fixed)', 'R and kappa=R k')]['Binf']/J['kd_coupling'][k]['Binf']-1 for k in J['kd_coupling'] if 'daughter' in k and 'kappa fixed' in k) | tol=0.5 | smallest change
main:507 | 1.12 | F:kd_coupling_outlet.json|J['kd_coupling']['b=20 daughter R1x0.7 R only (kappa fixed)']['Binf']
main:507 | 1.92 | F:kd_coupling_outlet.json|J['kd_coupling']['b=20 daughter R1x0.7 R and kappa=R k']['Binf']
main:509 | 1.8 | F:misspecification.json|J['(a) R1(layer1)+30%, parent channel']['e_tilde'][0]
main:509 | 11.9 | F:misspecification.json|J['(a) R1(layer1)+30%, parent channel']['e_tilde'][3]
main:509 | 1.4 | F:misspecification.json|J['(a) R1(layer2)+30%, parent channel']['e_tilde'][0]
main:509 | 6.1 | F:misspecification.json|J['(a) R1(layer2)+30%, parent channel']['e_tilde'][3]
main:509 | 1.40 | F:misspecification.json|J['(a) R1(layer1)-30%, parent channel']['B_inf']
main:509 | 1.34 | F:misspecification.json|J['(a) R1(layer2)-30%, parent channel']['B_inf']
main:509 | 1.26 | F:misspecification.json|J['(e) D+30%, parent, nu=0.8, b=20']['B_inf']
main:509 | 0.422 | F:misspecification.json|J['(d1) vG NH4->NO2->NO3, R=(2,1,1), b=20, species-3 channel']['e_tilde'][3]
main:509 | 0.397 | F:misspecification.json|J['(d1) vG NH4->NO2->NO3, R=(2,1,1), b=20, species-3 channel']['e_opt'][3]
main:509 | 8.61 | F:misspecification.json|J['(d2) mobile intermediate R=(3,1,2), b=20, species-3 channel']['e_tilde'][3]
main:509 | 0.005 | F:misspecification.json|mx(abs(a-b) for k, v in J.items() if 'interface' in k for a, b in zip(v['e_tilde'], v['e_opt'])) | upper bound "at most 0.005"
# ----------------------------------------------------------------------------- semi-synthetic column (E7)
main:518 | 12.5 | F:semi_synthetic.json|J['huang_fit']['per_depth_ADE'][-1]['x']/100 + 0.5 | tol=0 | column length (data)
main:518 | 12 | F:semi_synthetic.json|len(J['huang_fit']['per_depth_ADE']) | tol=0
main:518 | 0.576 | F:semi_synthetic.json|J['huang_fit']['ADE nu=1']['v']
main:518 | 1.233 | F:semi_synthetic.json|J['huang_fit']['ADE nu=1']['D']
main:518 | 0.116 | F:semi_synthetic.json|J['huang_fit']['ADE nu=1']['rmse']
main:518 | 0.655 | F:semi_synthetic.json|J['huang_fit']['fractional nu']['v']
main:518 | 0.0737 | F:semi_synthetic.json|J['huang_fit']['fractional nu']['D']
main:518 | 0.976 | F:semi_synthetic.json|J['huang_fit']['fractional nu']['nu']
main:518 | 0.086 | F:semi_synthetic.json|J['huang_fit']['fractional nu']['rmse']
main:518 | 234 | F:semi_synthetic.json|J['huang_fit']['ADE nu=1']['aic']-J['huang_fit']['fractional nu']['aic']
main:518 | 0.09 | F:semi_synthetic.json|J['huang_fit']['per_depth_ADE'][0]['alpha_L']
main:518 | 4.9 | F:semi_synthetic.json|J['huang_fit']['per_depth_ADE'][-1]['alpha_L']
main:518 | 0.10 | F:semi_synthetic.json|J['b=400']['Da1']
main:518 | 0.25 | F:semi_synthetic.json|J['b=1000']['Da1']
main:518 | 0.40 | F:semi_synthetic.json|J['b=400']['parent']['relL2_median']
main:518 | 0.66 | F:semi_synthetic.json|J['b=1000']['parent']['relL2_median']
main:518 | 0.94 | F:semi_synthetic.json|J['b=400']['daughter']['relL2_median']
main:518 | 0.95 | F:semi_synthetic.json|J['b=1000']['daughter']['relL2_median']
main:518 | 0 | F:semi_synthetic.json|mx(abs(J[b]['both']['relL2_median']-J[b]['parent']['relL2_median']) for b in ('b=400', 'b=1000')) | tol=5e-4 | both = parent to three digits
main:518 | 1.000 | F:semi_synthetic.json|mn(J[b][c]['det_band_coverage_mean'] for b in ('b=400', 'b=1000') for c in ('parent', 'daughter'))
main:518 | 1.07 | F:semi_synthetic.json|mn(J[b][c]['point_halfwidth'] for b in ('b=400', 'b=1000') for c in ('parent', 'daughter'))
main:518 | 1.89 | F:semi_synthetic.json|mx(J[b][c]['point_halfwidth'] for b in ('b=400', 'b=1000') for c in ('parent', 'daughter'))
main:518 | 0.951 | F:semi_synthetic.json|mn(J[b][c]['gp_cov_pointwise'] for b in ('b=400', 'b=1000') for c in ('parent', 'daughter'))
main:518 | 0.981 | F:semi_synthetic.json|mx(J[b][c]['gp_cov_pointwise'] for b in ('b=400', 'b=1000') for c in ('parent', 'daughter'))
main:518 | 0 | F:semi_synthetic.json|mx(J[b][c]['gp_cov_simultaneous'] for b in ('b=400', 'b=1000') for c in ('parent', 'daughter')) | tol=0
# ----------------------------------------------------------------------------- fractional extension
main:521 | 0.978 | E:E6.json|J['nitrif_nu0.8_b20'][0]['e_opt']
main:521 | 0.905 | E:E6.json|J['nitrif_nu0.8_b20'][1]['e_opt']
main:521 | 0.801 | E:E6.json|J['nitrif_nu0.8_b20'][2]['e_opt']
main:521 | 0.691 | E:E6.json|J['nitrif_nu0.8_b20'][3]['e_opt']
main:521 | 1.05 | E:E6.json|J['nitrif_nu0.8_b20'][0]['R+30%']
main:521 | 4.78 | E:E6.json|J['nitrif_nu0.8_b20'][1]['R+30%']
main:521 | 12.55 | E:E6.json|J['nitrif_nu0.8_b20'][2]['R+30%']
main:521 | 32.3 | E:E6.json|J['nitrif_nu0.8_b20'][3]['R+30%']
main:521 | 1.24 | E:E6.json|mn(r['R-30%'] for r in J['nitrif_nu0.8_b20'])
main:521 | 1.25 | E:E6.json|mx(r['R-30%'] for r in J['nitrif_nu0.8_b20'])
main:521 | 1.244 | E:E6.json|J['nitrif_nu0.8_b20'][0]['R-30%_Binf']
main:521 | 0 | F:misspecification.json|mx(abs(round(a, 3)-round(b, 3)) for k, v in J.items() if k.startswith('(b)') and k.endswith('parent') for a, b in zip(v['e_tilde'], v['e_opt'])) | tol=1e-9 | parent channel: tempered vs additive agree to three digits
main:521 | 0.30 | F:misspecification.json|mn(v['B_inf'] for k, v in J.items() if k.startswith('(b)'))
main:521 | 0.47 | F:misspecification.json|mx(v['B_inf'] for k, v in J.items() if k.startswith('(b)'))
main:521 | 0 | F:misspecification.json|J['(c) truth nu=(0.8,0.9), model nu=0.8: parent']['B_inf'] | tol=1e-10 | parent unaffected
main:521 | 7.3 | F:misspecification.json|J['(c) truth nu=(0.8,0.9), model nu=0.8: daughter']['B_inf']
main:521 | 2.45 | F:misspecification.json|J["(c') truth nu=(0.8,0.9), model nu=0.9: daughter"]['B_inf']
# ----------------------------------------------------------------------------- limitations (Sec. 8)
main:538 | 5.6 | Q:v_over_D | tol=0.05
main:538 | -2.1e-2 | F:kd_coupling_outlet.json|J['outlet']['15.75']['shift']
main:538 | -1.6e-3 | F:kd_coupling_outlet.json|J['outlet']['16.26']['shift']
main:538 | 4e-6 | F:kd_coupling_outlet.json|J['outlet']['17.26']['shift']
main:538 | 0.49 | F:kd_coupling_outlet.json|15.75-15.259145721162957
main:538 | 1 | F:kd_coupling_outlet.json|16.26-15.259145721162957 | tol=0.01
main:538 | 2 | F:kd_coupling_outlet.json|17.26-15.259145721162957 | tol=0.01
main:540 | 5.8 | E:E4.json|J['atrazine_DEA_nu0.9']['roots'][0]['depths'][0]/100 | atrazine b1 about 5.8 m
main:542 | 0.30 | F:misspecification.json|mn(v['B_inf'] for k, v in J.items() if k.startswith('(b)'))
main:542 | 0.47 | F:misspecification.json|mx(v['B_inf'] for k, v in J.items() if k.startswith('(b)'))
main:544 | 1.05 | F:near_blind_band_local.json|mn(r['ratio'] for r in J['1.0'])
main:544 | 1.2 | F:near_blind_band_local.json|mx(r['ratio'] for k in J for r in J[k]) | upper end over nu = 1 and 0.8
main:550 | 15 | Q:blindR_nu1_b1 | tol=0.5 | "about 15 cm"
main:550 | 16 | Q:MR_blind_eta0.01_excess_pct
# ----------------------------------------------------------------------------- Supplementary Material
SM:223 | 1e-12 | E:E1.json|mx(max(abs(r['cvx_d']-r['lp_d']), abs(r['cvx_d']-r['pair_d']), abs(r['cvx_pd']-r['lp_pd'])) for r in J['solver_crosscheck'] if r['delta'] >= 1e-6) | tol=5e-13 | upper bound; the LP column is a HiGHS CROSS-CHECK only
SM:225 | 0.534 | Q:holder_x25_par_d1e-08_lo | exponent at delta = 1e-8
SM:225 | 0.518 | Q:holder_x25_par_d1e-24_hi
SM:225 | 0.932 | Q:holder_x25_dau_d1e-08_lo
SM:225 | 0.728 | Q:holder_x25_dau_d1e-24_lo
SM:225 | 0.729 | Q:holder_x25_dau_d1e-24_hi
SM:225 | 45.2575 | Q:lipschitz_cert_low
SM:225 | 45.2625 | Q:lipschitz_cert_up
SM:225 | 45.2612 | Q:lipschitz_sup_T_over_G2
SM:225 | 0.814 | Q:holder_x40_par_d1e-08_lo
SM:225 | 0.807 | Q:holder_x40_par_d1e-24_lo
SM:225 | 58.0474 | Q:diffusive_blind_b1
SM:225 | 0.4460 | Q:diffusive_blind_both_d1e-07 | tol=1e-4 | printed 0.4460 for the certified interval [0.44609, 0.4461]
SM:225 | 0.2918 | Q:diffusive_blind_both_d1e-09 | tol=1e-4
SM:225 | 14.65 | Q:diffusive_blind_gain_pct_d1e-07
SM:225 | 26.5 | Q:diffusive_blind_gain_pct_d1e-09
SM:225 | 0.830846 | Q:diffusive_floor
SM:227 | 1.6e-89 | T:robin_two_layer_check_dps120.out|distinct layers nu=1\.0.*= ([0-9.e+-]+) | tol=0.05e-89 | upper bound (nu = 1 rows)
SM:227 | 1.4e-88 | T:robin_two_layer_check_dps120.out|distinct layers nu=0\.8.*= ([0-9.e+-]+) | tol=0.05e-88 | upper bound (nu = 0.8 rows)
SM:229 | 1.8e-8 | F:semi_synthetic.json|J['huang_fit']['inversion_check_max_abs'] | tol=1e-9
"""

UPPER = ('upper bound',)


def parse():
    out = []
    for line in ROWS.strip().split('\n'):
        if not line.strip() or line.startswith('#'):
            continue
        parts = [p.strip() for p in line.split(' | ')]
        where, text, src = parts[:3]
        tol, note = None, ''
        for p in parts[3:]:
            if p.startswith('tol='):
                tol = float(p[4:])
            else:
                note = p
        val = float(text)
        if tol is None:
            m = re.match(r'-?(\d+)(?:\.(\d+))?(?:e(-?\d+))?$', text)
            d = len(m.group(2) or ''); e = int(m.group(3) or 0)
            tol = 0.5 * 10 ** (e - d) * 1.0001
        kind = 'upper' if note.startswith('upper bound') else 'value'
        f = where.split(':')[0]
        tex = 'SM.tex' if f == 'SM' else 'main.tex'
        out.append(dict(where='%s:%s' % (tex, where.split(':')[1]), text=text, value=val, tol=tol, kind=kind, src=src, note=note))
    return out


PRODUCER = {  # output file -> script that writes it
    'paper_quick.json': 'src/chainsideways/paper_quick.py (run_all.py --quick)',
    'E1.json': 'src/chainsideways/experiments.py e1 (quick)', 'E4.json': 'src/chainsideways/experiments.py e4 (quick)',
    'E6.json': 'src/chainsideways/experiments.py e6 (quick)', 'E8.json': 'src/chainsideways/experiments.py e8 (quick)',
    'E1_full.json': 'src/chainsideways/experiments.py e1 (full)',
    'flux_fig3.json': 'scripts/flux_channel_comparison.py', 'flux_fig4.json': 'scripts/flux_channel_comparison.py',
    'identifiability_ci_nitrif.json': 'scripts/identifiability_ci.py (tag E)', 'identifiability_ci_disp.json': 'scripts/identifiability_ci.py (tag F)',
    'identifiability_ci_nitrif_allfreq.json': 'scripts/identifiability_ci.py (E5_THR=0)', 'identifiability_ci_disp_allfreq.json': 'scripts/identifiability_ci.py (E5_THR=0)',
    'robin_two_layer_check_dps120.out': 'scripts/robin_two_layer_check.py (DPS=120)', 'symbol_bruteforce.txt': 'scripts/symbol_bruteforce.py',
}


def producer(src):
    if src.startswith('Q:'):
        return PRODUCER['paper_quick.json']
    f = src[2:].split('|')[0]
    return ' + '.join(PRODUCER.get(x, 'scripts/' + re.sub(r'\.(json|out|log|txt)$', '.py', x).replace('_out_', '_').replace('.py', '.py')) for x in f.split('+'))


if __name__ == '__main__':
    rows = parse()
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(rows, open(os.path.join(here, 'paper_numbers.json'), 'w'), indent=1)
    with open(os.path.join(here, 'NUMBERS.md'), 'w') as F:
        F.write('# Every checked number of the paper and the code that produces it\n\n'
                'Generated by `expected/spec.py` (edit the table there). "upper" = the paper states a bound.\n'
                'Q = recomputed by quick mode; E = quick-mode experiment; F/T = full-mode script (stored output in results_reference/full/).\n\n'
                '| where | paper | kind | source | produced by | note |\n|---|---|---|---|---|---|\n')
        for r in rows:
            F.write('| %s | %s | %s | `%s` | %s | %s |\n' % (r['where'], r['text'], r['kind'], r['src'].replace('|', '\\|'), producer(r['src']), r['note'].replace('|', '/')))
    print('wrote %d entries to expected/paper_numbers.json and expected/NUMBERS.md' % len(rows))
