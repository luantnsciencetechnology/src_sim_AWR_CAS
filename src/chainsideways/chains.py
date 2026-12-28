"""Parameter sets for the three 'real' chains (sources in params_sources.md).  Two-species truncations.
Source tags: [V] read in the cited source, [A] assumption (not data), [D] derived from source values.
"""
import numpy as np
from .model import Params


def nitrification(nu=1.0):
    """NH4+ -> NO2-  (van Genuchten 1985, Example 1 = Cho 1971 setting).  Units: cm, h.
    [V] v = 1 cm/h, D = 0.18 cm^2/h, R1 = 2, R2 = 1, mu1 R1 = 0.01 /h, mu2 = 0.1 /h (Eq. 42 and Appendix 5-6).
    [V] decay coefficient used directly (NR = 0 in the input file), so kap1 = 0.01 /h, kap2 = R2 mu2 = 0.1 /h; y = 1.
    [A] nu < 1 and tau = 1 h are our model extension (not in the source)."""
    R = [2.0, 1.0]; kap = [0.01, 0.1]
    return Params(a=0.0, D=[0.18, 0.18], v=[1.0, 1.0], phi=[1.0, 1.0], R=[R, R], kap=[kap, kap], y=[1.0],
                  nu=nu, tau=1.0, name=f"nitrification_vG1985_nu{nu}")


def quezada_chain(nu=1.0):
    """species 1 -> 2 of the four-species sequential test problem of Quezada, Clement, Lee (2004) Table 4
    (the Bauer et al. 2001 problem).  Units: m, d.
    [V] v = 1.0 m/d, longitudinal dispersivity 10.0 m, R1 = 5.3, R2 = 1.9, K1 = 7e-4 /d, K2 = 5e-4 /d, Y = 1.0,
        decay in both phases (Eq. 56: terms k_i R_i C_i)  =>  kap_i = R_i K_i  [D].
    [D] D = alpha_L v = 10 m^2/d (1-D longitudinal reduction of the 3-D problem; transverse spreading ignored)."""
    R = [5.3, 1.9]; kap = [5.3 * 7e-4, 1.9 * 5e-4]
    return Params(a=0.0, D=[10.0, 10.0], v=[1.0, 1.0], phi=[0.15, 0.15], R=[R, R], kap=[kap, kap], y=[1.0],
                  nu=nu, tau=1.0, name=f"quezada2004_T4_nu{nu}")


def atrazine_dea(nu=1.0, rho_b=1.5, theta=0.3, foc=0.01, v=2.0, alphaL=5.0, Koc=(100.0, 110.0)):
    """atrazine -> desethylatrazine (DEA).  Units: cm, d.
    [V] PPDB atrazine: Koc = 100 mL/g; DT50 lab 20C = 66 d (B4); DEA formation fraction 0.21 (major metabolite).
    [V] PPDB desethylatrazine: Koc = 110 mL/g; DT50 lab 20C = 170 d (R3); molar mass 187.63.
    [V] PPDB is internally inconsistent: DEA page also gives 'Log Koc 1.90 (R3)' => Koc ~ 79; atrazine page gives
        Koc range 89-513 (R3) and Kfoc = 174.  Sensitivity: Koc=(100,110) default, (100,79), (174,110), (174,79).
    [D] molar mass atrazine C8H14ClN5 = 215.68 g/mol (computed from the formula; not read from PPDB);
        mass yield y = 0.21 * 187.63/215.68 = 0.1827.
    [A] soil: rho_b = 1.5 g/cm3, theta = 0.3, f_oc = 0.01, v = 2 cm/d, alpha_L = 5 cm  (ASSUMED, typical values).
    R = 1 + rho_b f_oc Koc / theta ; k = ln2/DT50 (whole-soil, both phases) ; kap = R k."""
    Koc = list(Koc); DT50 = [66.0, 170.0]
    R = [1 + rho_b * foc * K / theta for K in Koc]
    kap = [Ri * np.log(2) / T for Ri, T in zip(R, DT50)]
    y = 0.21 * 187.63 / 215.68
    D = alphaL * v
    return Params(a=0.0, D=[D, D], v=[v, v], phi=[theta, theta], R=[R, R], kap=[kap, kap], y=[y],
                  nu=nu, tau=1.0, name=f"atrazine_DEA_nu{nu}_Koc{Koc[0]:g}_{Koc[1]:g}")


def topsoil_over_nitrification(nu=1.0, a=10.0):
    """[A] illustrative two-layer column: hypothetical topsoil (R = 3, 1; kap = 0.03, 0.2 /h) over the
    van Genuchten (1985) nitrification subsoil.  Used only for the two-layer blind-depth check."""
    sub = nitrification(nu)
    return Params(a=a, D=[0.18, 0.18], v=[1.0, 1.0], phi=[1.0, 1.0], R=[[3.0, 1.0], sub.R[1]],
                  kap=[[0.03, 0.2], sub.kap[1]], y=[1.0], nu=nu, tau=1.0, name=f"topsoil_over_nitrif_nu{nu}")
