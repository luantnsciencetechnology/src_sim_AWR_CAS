# chain-sideways

Code for the paper *"Which species should a buried sensor measure? Blind depths and inlet reconstruction for decay chains in
layered soil"* (manuscript prepared for *Advances in Water Resources*).
It reproduces every figure, table and number of the main text (`paper/main.tex`) and of the Supplementary
Material (`paper/SM.tex`).

Repository: `https://github.com/[repository]` · Licence: MIT (`LICENSE`).

## Install

Python ≥ 3.10.

```bash
git clone https://github.com/[repository].git
cd <repository>
pip install -r requirements.txt
```

The package needs only numpy (≥ 2.0), scipy, mpmath and matplotlib. pandas and openpyxl are used by one script
(the semi-synthetic column), and sympy by one symbolic check. Nothing needs compiling.

## Run

| command | what it does | time (2 cores) |
|---|---|---|
| `python run_all.py` | quick mode: recomputes 162 numbers of the paper plus the quick versions of experiments E1–E8 into `results/quick/` | about 1 min (63 s measured) |
| `python run_all.py --compare` | quick mode, then checks **every** number listed in `expected/paper_numbers.json` (347 numbers) against the paper and prints the mismatches | about 1 min |
| `python run_all.py --compare-only` | the check alone, on existing results | seconds |
| `python run_all.py --full` | every script (Monte Carlo study, semi-synthetic column, all two-channel cells, prior study, ...) into `results/full/` | see [Full mode](#full-mode) |
| `python run_all.py --full --only flux_channel_comparison.py` | one full-mode job | |
| `python run_all.py --figures` | also redraws Figs 1–5 into `results/figures/` (PDF and PNG) | 10 s |
| `python -m pytest -q tests` | 9 regression tests | 10 s |
| `notebooks/quick_reproduction.ipynb` | Colab notebook: install, quick mode, compare, figures | about 2 min |

`-j N` sets the number of parallel processes (default 2).

### How `--compare` works

`expected/spec.py` lists, for each number printed in the paper, its location (`file:line`), the printed
value and the output that produces it; `python expected/spec.py` writes `expected/paper_numbers.json` and the
readable table `expected/NUMBERS.md`. The tolerance is half a unit of the last printed digit, unless the
table says otherwise (e.g. "about 14 times"); numbers stated as bounds ("at most", "below") are checked as
bounds. A number is taken from

* `results/quick/` if quick mode produces it (162 numbers);
* `results/full/<file>` if a full run produced the file, otherwise the stored full-run output in
  `results_reference/full/<file>` (185 numbers; the report says `stored`). After `run_all.py --full` all 347
  numbers are recomputed. The stored outputs were produced by `run_all.py --full -j 2` with this package
  (36 min on 2 cores, `results_reference/full/RUNTIMES.txt`).

The full report (every number, computed value, origin, pass/fail) is written to `results/compare_report.json`.

**Current result** (quick and full mode recomputed with this package): all numbers listed in
`expected/paper_numbers.json` match the manuscript.

Qualitative statements (for example "the better channel is the parent at all three depths") and input
parameters are not in the list.

## Solvers: no reported number depends on an LP solver

* One-channel optimal errors: exact value on the frequency grid from the upper concave envelope
  (`chainsideways/analysis/onelayer.py: e_single`) or the convex elimination solver (`chainsideways/recovery.py: eopt_cvx`).
* Two-channel optimal errors: `chainsideways/analysis/twochannel.py: two_channel`. λ₀ is eliminated exactly, and nested
  golden-section searches in log λ minimise the convex dual. The upper bound is the dual value rechecked on a
  4× refined grid that includes a power-law grid around the blind frequency (`refine_check`). The lower bound is the primal value on the active atoms. It is computed by
  exact enumeration of basic solutions (`atoms_lp_max`); it gives the same values as an LP solver (test `test_atoms_lower_bound_is_exact_lp_optimum`) and every candidate
  is made exactly feasible, so the bound is valid whatever the rounding.
* Misspecified methods: exact worst case on the grid (worst-case lemma, `chainsideways/experiments.py: worst_case_linear`).

scipy's HiGHS is called only in places marked **CROSS-CHECK**: `scripts/lp_failure_demo.py` (the illustration that
a full-grid LP fails at δ ≤ 10⁻⁵, quoted as a negative result in Sec. 7.1), `scripts/grid_lp_crosscheck.py`,
`rates_crosscheck.py`, `flipflop_and_sorption.py` (an independent LP implementation; the numbers the paper quotes from it are
recomputed without LP in `paper_quick.py`), the `lp_*` columns of experiment E1 (solver cross-check, SM
"three independent solvers agree"), and one unit test.

## Layout

```
run_all.py                 quick / full / compare driver
src/chainsideways/         model, symbol (mpmath and numpy), fastest paths, blind depths,
                           time-domain FV + L1 scheme, recovery solvers, experiments E1-E8
  paper_quick.py           quick recomputation of the paper's numbers (writes results/quick/paper_quick.json)
  analysis/                second, independent implementation: onelayer (symbol, envelope, worst-case lemma),
                           twochannel (two-channel certified solver), mpsymbol (mpmath symbol, brute force),
                           flux_inlet (two-layer flux-inlet symbol and brute force)
scripts/                   full-mode scripts, one per computation (named by content)
figures/make_figs.py       Figs 1-5
expected/                  spec.py -> paper_numbers.json, NUMBERS.md
results_reference/         stored outputs: quick/ (regression copy of quick mode), full/ (outputs of every script)
tests/                     pytest
notebooks/quick_reproduction.ipynb
data/README.md             how to obtain the HydroShare workbook for the semi-synthetic column
params_sources.md          source of every parameter value ([V] verified, [D] derived, [A] assumed, [U] unverified)
```

Every path is relative to the repository; scripts write to `results/full/` (or `$CHAIN_RESDIR`).

## Map: paper → code

Line-by-line for every checked number (file:line in `paper/main.tex` and `paper/SM.tex`): `expected/NUMBERS.md`. Summary:

### Figures

| figure (EPS and PDF in `paper/figs/`) | data | script |
|---|---|---|
| Fig. 1 schematic | none | `figures/make_figs.py` |
| Fig. 2 blind depths (a) \|Γ₂/Γ₁\| map, (b) daughter-only error near b₁ (MR) | symbol computed in the figure script; b₁, ω₁, r_daughter, F from `rates_and_blind_zone.json` | `figures/make_figs.py`, `scripts/rates_and_blind_zone.py` |
| Fig. 3 value of the daughter channel (MR and MA, flux inlet) | `flux_fig3.json` | `scripts/flux_channel_comparison.py` |
| Fig. 4 misspecification (flux inlet) | `flux_fig4.json` | `scripts/flux_channel_comparison.py` (quick: `paper_quick.py` §7) |
| Fig. 5 fastest-path map | `E2.json` | `chainsideways.experiments.e2` |

### Tables

| table | script |
|---|---|
| `tab:params` (inputs) | `src/chainsideways/chains.py`, `analysis/twochannel.py`; sources in `params_sources.md` |
| `tab:blind2` two-layer blind depths | `scripts/rates_and_blind_zone.py` part 3 (n = 1 also in `paper_quick.py` §2) |
| `tab:clock` Monte Carlo identification | `scripts/identifiability_ci.py` (tags `nitrif`, `disp`; all-frequency runs `*_allfreq` with `E5_THR=0`) |

### Numbers in the text

| section | numbers | quick mode | full mode |
|---|---|---|---|
| Abstract, Introduction | 15.3 cm, 16 %, 2.7 cm, 5–7 %, coverage, interval lengths | `paper_quick.py` | `identifiability_ci.py` |
| §2 noise models | r_parent = 0.71, r_daughter = 0.055, η equivalents; tempered 0.30–0.47E | `paper_quick.py` §3 | `misspecification.py` |
| §3 symbol | brute-force agreement 7×10⁻³⁵; FV + L1 errors 5.9e-3, 2.4e-3, 9.1e-4 | `experiments.e1` (h = 0.2, 0.1) | `symbol_bruteforce.py`, `experiments.e1` full (h = 0.05) |
| §4 stability | e₁/e₂ = 0.97/1.35/1.67 vs 2.30; F = 0.91969, F₊ = 0.56057; causal comparison | `paper_quick.py` §8 | `causal_class.py` |
| §7.1 computation | certificate widths, 315 cells, HiGHS illustration | | `flux_channel_comparison.py`, `prior_sensitivity.py`, `lp_failure_demo.py` (CROSS-CHECK) |
| §7.2 blind depths | 15.259/30.650/46.040, ω's, 15.391n, ν = 0.9/0.8/0.6, τ invariance, near-interface depths, band constant c_b, widths, MR costs | `paper_quick.py` §1–3, §6 | `robin_inlet.py`, `near_blind_band.py`, `near_blind_band_local.py`, `rates_and_blind_zone.py`, `prior_sensitivity.py` |
| §7.3 channels | MR gains 7.2/5.45/2.7 %, MA ratios 1.08–1.47 / 1.01–1.38, certified [0.31447, 0.31450], gains 0/7.9/18.9/25.2 %, prior ranges, b_max | `paper_quick.py` §4–5, `experiments.e8` | `flux_channel_comparison.py` |
| §7.4 chemical clock | Table `tab:clock`, coverage ranges, all-frequency coverage | | `identifiability_ci.py` |
| §7.5 misspecification | Fig. 4a values, κ = Rk values, Da sweep, daughter biases, two layers, omitted species, interface | `paper_quick.py` §7, `experiments.e6` | `misspecification.py`, `kd_coupling_outlet.py` |
| §7.6 semi-synthetic column | fits, ΔAIC, dispersivities, reconstruction errors, coverages | | `semi_synthetic.py` (needs `data/`) |
| §7.7 fractional extension | 0.978/0.905/0.801/0.691, 1.05/4.78/12.55/32.3, B∞ | `experiments.e6` | `misspecification.py` |
| §9 limitations | outlet shifts −2.1e-2, −1.6e-3, +4e-6 cm | | `kd_coupling_outlet.py` |
| SM numerics | Hölder exponents, Lipschitz [45.2575, 45.2625] = 45.2612, gain at b = 58.0474, floor 0.830846, 1.6e-89 (ν = 1) and 1.4e-88 (ν = 0.8), 1.8e-8 | `paper_quick.py` §8 | `rates_and_blind_zone.py`, `robin_two_layer_check.py` (DPS=120), `semi_synthetic.py` |

## Full mode

`python run_all.py --full -j 2` runs 31 jobs in two phases; phase 2 needs outputs of phase 1. The arguments of
each job are in `JOBS` in `run_all.py`. `semi_synthetic.py` is skipped when the workbook in `data/` is missing;
`--compare` then uses the stored output. On 2 cores the whole run takes about 35 min.

The Monte Carlo study (`identifiability_ci.py`) fits nearly flat profile likelihoods, so the last-digit rounding
of the BLAS kernel can change single replicates. Coverages do not change; median interval lengths move by up to
0.002 (ln q) and 0.02 (profile lengths). The paper therefore prints ln q lengths to two decimals and profile
lengths for unknown input in whole log units, and `expected/` uses matching tolerances; `--compare` passes with
the OpenBLAS Haswell and SkylakeX kernels.

Wall-clock seconds per job (`results_reference/full/RUNTIMES.txt`):

| job | s |
|---|---|
| `robin_two_layer_check.py` | 1 |
| `robin_inlet.py` | 1 |
| `robin_two_layer_check.py` | DPS=120 1 |
| `near_blind_band.py` | 21 |
| `identifiability_ci.py` | disp 148 |
| `identifiability_ci.py` | nitrif 245 |
| `identifiability_ci.py` | disp_allfreq 291 |
| `misspecification.py` | 6 |
| `identifiability_ci.py` | nitrif_allfreq 447 |
| `rates_and_blind_zone.py` | 48 |
| `prior_sensitivity.py` | 101 |
| `kd_coupling_outlet.py` | 3 |
| `tie_check.py` | 0 |
| `lp_failure_demo.py` | 1 |
| `symbol_bruteforce.py` | 4 |
| `causal_class.py` | 169 |
| `fastest_path_coefficients.py` | 21 |
| `interface_coefficient_sign.py` | 21 |
| `interface_coefficient_symbolic.py` | 1 |
| `blind_depths.py` | 70 |
| `spectral_ratio.py` | 0 |
| `misspecification_direction.py` | 31 |
| `limiting_bias.py` | 6 |
| `grid_lp_crosscheck.py` | 89 |
| `layer1_blind_depths.py` | 40 |
| `flipflop_and_sorption.py` | 33 |
| `E1_full` | 27 |
| `rates_crosscheck.py` | 88 |
| `near_blind_band_local.py` | 6 |
| `flux_channel_comparison.py` | 82 |
| `semi_synthetic.py` | 11   (needs data/HydroShare_Ghanbarian2025_BTC.xlsx; stored output kept) |

## Citation

[to be added after publication]
