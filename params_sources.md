# Parameter sources (checked 17/12/2026)

Tags: **[V]** value read in the cited source (page/table given); **[D]** derived from [V] values by the stated formula;
**[A]** assumption made by us (not data); **[U]** not verified (source not obtained).

## 1. Nitrification NH4+ -> NO2- (-> NO3-) (`chains.nitrification`)
Source: M.Th. van Genuchten, Comput. Geosci. 11(2) (1985) 129–147, Example 1 (setting of Cho 1971), Eq. (42), p. 133;
input/output listing Appendices 5–6.
| quantity | value | tag | note |
|---|---|---|---|
| v | 1 cm/h | [V] | Eq. (42) |
| D | 0.18 cm²/h | [V] | Eq. (42) |
| R1 (NH4+), R2 (NO2-), R3 (NO3-) | 2, 1, 1 | [V] | Eq. (42) |
| decay coefficient species 1 | μ1R1 = 0.01 /h | [V] | Eq. (42); input DONE(1)=0.01 with NR=0 (code line 064–067: DONE multiplied by R only if NR=1) |
| μ2 | 0.1 /h | [V] | Eq. (42); R2 = 1 so κ2 = 0.1 /h [D] |
| μ3 | 0 | [V] | species 3 not used (m = 2 truncation) |
| yield | 1 | [D] | sequential chain in Eq. (5b) without stoichiometric factor (concentrations in N-equivalents assumed) |
| ν < 1, τ = 1 h | n/a | [A] | our fractional extension |
Note: the source uses a third-type (flux) inlet condition; the paper states results are nearly identical to Cho's
first-type solution for these parameters. We use the first-type (Dirichlet) inlet.

## 2. Four-species sequential test problem (Bauer et al. 2001 problem) (`chains.quezada_chain`)
Source: C.R. Quezada, T.P. Clement, K.-K. Lee, Adv. Water Resour. 27 (2004) 507–520, Table 4 (p. 516) and Eq. (56)
(decay terms k_i R_i C_i: decay in both phases) (refpdf/Quezada2004_AWR.pdf). The species are not named in Table 4.
| quantity | value | tag |
|---|---|---|
| v | 1.0 m/d | [V] |
| α_L | 10.0 m | [V] |
| R1, R2 | 5.3, 1.9 | [V] |
| K1, K2 | 7e-4 /d, 5e-4 /d | [V] |
| Y | 1.0 | [V] |
| porosity | 0.15 | [V] (irrelevant for one layer) |
| D = α_L v | 10 m²/d | [D] (1-D reduction; transverse dispersion of the 3-D problem ignored) |
| κ_i = R_i K_i | 3.71e-3, 9.5e-4 /d | [D] |

## 3. Atrazine -> desethylatrazine (DEA) (`chains.atrazine_dea`)
Source: PPDB (Pesticide Properties DataBase, Univ. Hertfordshire), pages Reports/43.htm (atrazine) and Reports/695.htm
(desethylatrazine), accessed on 16/12/2026.
| quantity | value | tag | PPDB note |
|---|---|---|---|
| atrazine Koc | 100 mL/g | [V] | no source code shown; literature range 89–513 |
| atrazine Kfoc | 174 mL/g | [V] | not used |
| atrazine DT50 lab 20 °C | 66 d | [V] | code B4 (verified) |
| atrazine DT50 typical / field | 75 d / 29 d | [V] | not used |
| DEA formation fraction | 0.21 (major) | [V] | listed on atrazine page |
| DEA Koc | 110 mL/g | [V] | no source code shown |
| DEA DT50 lab 20 °C | 170 d | [V] | code R3 |
| DEA molar mass | 187.63 | [V] | |
| atrazine molar mass | 215.68 g/mol | [D] | computed from C8H14ClN5, not read from PPDB |
| mass yield y | 0.21·187.63/215.68 = 0.1827 | [D] | |
| ρ_b, θ, f_oc, v, α_L | 1.5 g/cm³, 0.3, 0.01, 2 cm/d, 5 cm | **[A]** | typical values, NOT data |
| R = 1 + ρ_b f_oc Koc/θ | 6.0 (atrazine), 6.5 (DEA) | [D] from [A] | |
| k = ln2/DT50, κ = R k | 0.0630, 0.0265 /d | [D] | whole-soil DT50 ⇒ both-phase decay |
| DEA log Koc (same page, "General literature", R3) | 1.90 ⇒ Koc ≈ 79 | [V] | **conflicts with Koc = 110 on the same page** |
**PPDB is internally inconsistent**: DEA Koc 110 or ≈79 (log Koc 1.90); atrazine Koc 100
(no source code), range 89–513 (R3), Kfoc 174. Hence R_DEA/R_atr ∈ [≈0.51, 1.08] depending on the choice; we do NOT claim either
mobility order. Sensitivity (`chains.atrazine_dea(Koc=(..,..))`, `scripts/flipflop_and_sorption.py`): (100,110): parent channel better, sign condition holds,
b1 ≈ 5.8 m (no information there); (100,79): parent marginally better; (174,110) and (174,79): daughter better from b ≈ 50–100 cm.

## 4. Not verified
- Hafner, Fenner, Salz, Soil biotransformation half-lives, Zenodo v1.1.0 (2026), doi:10.5281/zenodo.18245896:
  record page read (title/authors/licence/file list), but the data files were not obtained (**[U]**); no value used.
- Sun, Petersen, Bear (2001) Table 2 rates (k1..k4 = 0.05, 0.008, 0.005, 0.002 /d; yields 0.79, 0.74, 0.64; v = 0.4 m/d,
  α_L = 0.125 m) are [V] (p. 89–90) but are steady-state, R not given ⇒ not used for the transient symbol.
- Huang et al. (1995) hydraulic parameters: the HydroShare workbook contains BTCs only (no ρ_b, θ, D, v); v, D (and ν) are fitted in `scripts/semi_synthetic.py`.
