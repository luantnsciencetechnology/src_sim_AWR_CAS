r"""Blind depths of the daughter channel (blind-depth lemma).

One layer: Gamma_2(b, w) = G (e^{b mu(p1)} - e^{b mu(p2)}) = 0  <=>  b (mu(p1) - mu(p2)) in 2 pi i Z \ {0}
  => need Re Delta(w0) = 0, Delta = mu(p1) - mu(p2);  b_n = 2 pi n / |Im Delta(w0)|.
  Existence <=> (R1 - R2)(kap2 - kap1) > 0   (sufficiency: IVT; necessity: monotonicity of Re sqrt in a sector, blind-depth lemma(ii)).
Two layers (sensor in layer 2, L = b - a):  Gamma_2(b) = 0  <=>  exp(L Delta_2) = Z,  Z = 1 - c2(a)/(G_2 c1(a)),
  Delta_2 = mu_2(p_12) - mu_2(p_22), G_2 = q_22/(p_22 - p_12):  L Delta_2 = Log Z + 2 pi i n  with L real > 0.
"""
import numpy as np
from scipy.optimize import brentq
from .model import Params, s_of_omega
from .symbol_np import gamma2


def _mu(D, v):
    return lambda z: (v - np.sqrt(v * v + 4 * D * z)) / (2 * D)


def delta_layer(pr: Params, j, omega):
    s = s_of_omega(omega, pr.nu, pr.tau)
    mu = _mu(pr.D[j], pr.v[j])
    return mu(pr.R[j][0] * s + pr.kap[j][0]) - mu(pr.R[j][1] * s + pr.kap[j][1])


def sign_condition(pr: Params, j=1):
    return (pr.R[j][0] - pr.R[j][1]) * (pr.kap[j][1] - pr.kap[j][0])


def blind_one_layer(pr: Params, j=1, lo=-6, hi=4, n=4000, nmax=3):
    lw = np.linspace(lo, hi, n)
    f = lambda l: delta_layer(pr, j, 10 ** l).real
    vals = f(lw)
    out = []
    for k in range(n - 1):
        if vals[k] * vals[k + 1] < 0:
            l0 = brentq(f, lw[k], lw[k + 1], xtol=1e-14)
            w0 = 10 ** l0
            im = delta_layer(pr, j, w0).imag
            out.append({"omega0": w0, "ImDelta": im, "depths": [2 * np.pi * m / abs(im) for m in range(1, nmax + 1)]})
    return out


def blind_two_layer(pr: Params, nrange=range(-40, 41), lo=-6, hi=3, npts=6000):
    """roots (omega_n, b_n) of Gamma_2(b, omega) with b > a.  Returns list of dicts (verified by |Gamma_2|)."""
    w = 10 ** np.linspace(lo, hi, npts)
    c1, c2 = gamma2(pr.a, w, pr)
    s = s_of_omega(w, pr.nu, pr.tau)
    p12 = pr.R[1][0] * s + pr.kap[1][0]; p22 = pr.R[1][1] * s + pr.kap[1][1]
    G2 = pr.y[0] * pr.kap[1][0] / (p22 - p12)
    Z = 1 - c2 / (G2 * c1)
    D2 = delta_layer(pr, 1, w)
    LZ = np.log(Z)
    res = []
    for nn in nrange:
        F = ((LZ + 2j * np.pi * nn) / D2)
        Fi = F.imag
        idx = np.where(Fi[:-1] * Fi[1:] < 0)[0]
        for k in idx:
            # reject branch-cut jumps of Log Z
            if abs(np.angle(Z[k]) - np.angle(Z[k + 1])) > np.pi:
                continue
            def fi(l):
                ww = 10 ** l
                cc1, cc2 = gamma2(pr.a, np.array([ww]), pr)
                ss = s_of_omega(ww, pr.nu, pr.tau)
                pp12 = pr.R[1][0] * ss + pr.kap[1][0]; pp22 = pr.R[1][1] * ss + pr.kap[1][1]
                GG = pr.y[0] * pr.kap[1][0] / (pp22 - pp12)
                zz = 1 - cc2[0] / (GG * cc1[0])
                return ((np.log(zz) + 2j * np.pi * nn) / delta_layer(pr, 1, ww)).imag
            l0 = brentq(fi, np.log10(w[k]), np.log10(w[k + 1]), xtol=1e-14)
            w0 = 10 ** l0
            cc1, cc2 = gamma2(pr.a, np.array([w0]), pr)
            ss = s_of_omega(w0, pr.nu, pr.tau)
            pp12 = pr.R[1][0] * ss + pr.kap[1][0]; pp22 = pr.R[1][1] * ss + pr.kap[1][1]
            GG = pr.y[0] * pr.kap[1][0] / (pp22 - pp12)
            zz = 1 - cc2[0] / (GG * cc1[0])
            L = ((np.log(zz) + 2j * np.pi * nn) / delta_layer(pr, 1, w0)).real
            if L > 0:
                g1, g2 = gamma2(pr.a + L, np.array([w0]), pr)
                res.append({"n": nn, "omega": w0, "b": pr.a + L, "absG2": abs(g2[0]), "absG1": abs(g1[0])})
    res.sort(key=lambda d: d["b"])
    return res
