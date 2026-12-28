"""Vectorized double-precision symbol for m = 2 (parent, daughter), two layers, x >= a.
Same stable multiple-reflection representation as symbol_mp; 2x2 lower-triangular matrices are stored
as triples (d1, d2, o) = [[d1, 0], [o, d2]].  Divided differences use the confluent branch
f[p1,p2] -> f'((p1+p2)/2) when |p1 - p2| is below 1e-7 (|p1|+|p2|+1).
Underflow (|Gamma| < 1e-308) returns 0, which is harmless for the LP (constraint coefficient 0).
"""
import numpy as np
from .model import Params, s_of_omega


def _dd(f, fp, p1, p2):
    h = p2 - p1
    small = np.abs(h) < 1e-7 * (np.abs(p1) + np.abs(p2) + 1)
    hs = np.where(small, 1.0, h)
    with np.errstate(all="ignore"):
        dd = (f(p2) - f(p1)) / hs
        dc = fp(0.5 * (p1 + p2))
    return np.where(small, dc, dd)


def _fun(P, f, fp):
    p1, p2, q = P                      # P = [[p1,0],[-q,p2]]
    return (f(p1), f(p2), -q * _dd(f, fp, p1, p2))


def _mul(A, B):
    return (A[0] * B[0], A[1] * B[1], A[2] * B[0] + A[1] * B[2])


def _add(A, B, c=1.0):
    return (A[0] + c * B[0], A[1] + c * B[1], A[2] + c * B[2])


def _solve(L, B):
    """L^{-1} B for 2x2 lower triangular."""
    x1 = B[0] / L[0]
    x2 = B[1] / L[1]
    o = (B[2] - L[2] * x1) / L[1]
    return (x1, x2, o)


def _P(pr: Params, j, s):
    return (pr.R[j][0] * s + pr.kap[j][0], pr.R[j][1] * s + pr.kap[j][1],
            pr.y[0] * pr.kap[j][0] * np.ones_like(s))


def gamma2(b, omega, pr: Params):
    """returns (Gamma_parent, Gamma_daughter) at depth b >= a for omega array."""
    assert pr.m == 2
    omega = np.atleast_1d(np.asarray(omega, dtype=float))
    s = s_of_omega(omega, pr.nu, pr.tau).astype(complex)
    D1, v1, D2, v2 = pr.D[0], pr.v[0], pr.D[1], pr.v[1]
    a = pr.a
    L = b - a
    sq1 = lambda z: np.sqrt(v1 ** 2 + 4 * D1 * z)
    sq2 = lambda z: np.sqrt(v2 ** 2 + 4 * D2 * z)
    P1, P2 = _P(pr, 0, s), _P(pr, 1, s)
    with np.errstate(all="ignore"):
        mu2 = lambda z: (v2 - sq2(z)) / (2 * D2)
        T2 = _fun(P2, lambda z: np.exp(L * mu2(z)), lambda z: -L / sq2(z) * np.exp(L * mu2(z)))
        if a == 0:
            return T2[0], T2[2]
        K = pr.K
        mu1p = lambda z: (v1 + sq1(z)) / (2 * D1)
        mu1m = lambda z: (v1 - sq1(z)) / (2 * D1)
        Mp = _fun(P1, mu1p, lambda z: 1 / sq1(z))
        Mm = _fun(P1, mu1m, lambda z: -1 / sq1(z))
        Sq = _fun(P1, lambda z: sq1(z) / D1, lambda z: 2 / sq1(z))
        Q = _fun(P1, lambda z: np.exp(-a * sq1(z) / D1), lambda z: -2 * a / sq1(z) * np.exp(-a * sq1(z) / D1))
        Ema = _fun(P1, lambda z: np.exp(a * mu1m(z)), lambda z: -a / sq1(z) * np.exp(a * mu1m(z)))
        M2 = _fun(P2, mu2, lambda z: -1 / sq2(z))
        H = _add(Mp, M2, -K)
        Rf = _solve(H, _add(Mm, M2, -K))
        TI = _solve(H, Sq)
        one = np.ones_like(s)
        IQR = _add((one, one, 0 * one), _mul(Q, Rf), -1.0)
        # Y = IQR^{-1} Ema e1 : vector (Ema[0], Ema[2])
        y1 = Ema[0] / IQR[0]
        y2 = (Ema[2] - IQR[2] * y1) / IQR[1]
        ca1 = TI[0] * y1
        ca2 = TI[2] * y1 + TI[1] * y2
        G1 = T2[0] * ca1
        G2 = T2[2] * ca1 + T2[1] * ca2
    G1 = np.nan_to_num(G1, nan=0.0); G2 = np.nan_to_num(G2, nan=0.0)
    return G1, G2


def rho(b, omega, pr: Params):
    G1, G2 = gamma2(b, omega, pr)
    return G2 / G1
