"""Fastest-information-path exponents (fastest-path theorem) and leading high-frequency coefficients (m = 2).

theta_path(r, r') = a sqrt(R[0][r]/D[0]) + (x-a) sqrt(R[1][r']/D[1]),  monotone r <= r' <= i.
theta*_i(x) = min over admissible monotone paths (dynamic programming over the conversion points {0, a, x}).
Leading coefficients (fastest-path theorem, m = 2, R_{1j} != R_{2j}):  Gamma_2 ~ sum_paths (c0_path / s) exp(a mu1^-(p_r1) + L mu2^-(p_r'2))
   c0(1,1) =  t1 G2inf,   c0(2,2) = -t2 G1inf,   c0(1,2) = W (G1inf - G2inf),
   Gjinf = q_{2j}/(R_{2j} - R_{1j}),  t_i = 2 r_i1/d1 / h_i,  h_i = r_i1/d1 + K r_i2/d2,
   W = 2 d2 r11 (K d1 r12 + d2 r21) / ((K d1 r12 + d2 r11)(K d1 r22 + d2 r21)),  r_ij = sqrt(R_ij), d_j = sqrt(D_j).
"""
import itertools
import numpy as np
from .model import Params


def theta_path(pr: Params, x, r, rp):
    a = min(pr.a, x)
    L = max(x - pr.a, 0.0)
    return a * np.sqrt(pr.R[0][r] / pr.D[0]) + L * np.sqrt(pr.R[1][rp] / pr.D[1])


def theta_star(pr: Params, x, i, admissible=None):
    """min over monotone paths r <= r' <= i (0-based species). Returns (theta*, argmin list, all dict)."""
    vals = {}
    for r in range(i + 1):
        for rp in range(r, i + 1):
            if admissible is not None and not admissible(r, rp):
                continue
            vals[(r, rp)] = theta_path(pr, x, r, rp)
    tmin = min(vals.values())
    arg = [k for k, t in vals.items() if abs(t - tmin) < 1e-12 * max(1, tmin)]
    return tmin, arg, vals


def lead_coeffs_m2(pr: Params):
    r = np.sqrt(np.array(pr.R, dtype=float))     # r[j][i]
    d1, d2 = np.sqrt(pr.D[0]), np.sqrt(pr.D[1])
    K = pr.K
    q21 = pr.y[0] * pr.kap[0][0]
    q22 = pr.y[0] * pr.kap[1][0]
    G1 = q21 / (pr.R[0][1] - pr.R[0][0])
    G2 = q22 / (pr.R[1][1] - pr.R[1][0])
    h = [r[0][i] / d1 + K * r[1][i] / d2 for i in range(2)]
    t = [2 * r[0][i] / d1 / h[i] for i in range(2)]
    W = 2 * d2 * r[0][0] * (K * d1 * r[1][0] + d2 * r[0][1]) / ((K * d1 * r[1][0] + d2 * r[0][0]) * (K * d1 * r[1][1] + d2 * r[0][1]))
    return {(0, 0): t[0] * G2, (1, 1): -t[1] * G1, (0, 1): W * (G1 - G2), "t": t, "G1inf": G1, "G2inf": G2, "W": W}
