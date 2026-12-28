"""Two-channel certified solver. One homogeneous layer, nitrification (van Genuchten 1985; Cho 1971),
nu = 1 unless stated, Dirichlet inlet, boundary target T = 1 unless stated.
Prior weight (squared): w(omega) = (1 + (tc*omega)^2)^beta.  Noise: ||g_i - Gamma_i f^|| <= delta_i (L2 in omega).
Two-channel optimal error (non-causal class, optimal-recovery theorem duality):
    e^2 = min_{l1,l2 >= 0} [ E^2 max_w (|T|^2 - l1|G1|^2 - l2|G2|^2)_+ / w  +  l1 d1^2 + l2 d2^2 ]
(l0 eliminated).  V is jointly convex in (l1, l2) and the partial minimum over l1 is convex in l2, so a nested
golden-section search on log l is exact for a unimodal function.  Certificate: lower bound = primal value of a
small LP on the near-active grid points (atoms; valid lower bound for the continuous problem), solved exactly
by enumeration of basic solutions; upper bound = dual value re-checked on a 4x refined grid.
"""
import os, sys, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onelayer import gamma, e_single, lam, mum
from scipy.optimize import brentq

def atoms_lp_max(c, A):
    """Exact max c.mu s.t. A mu <= 1, mu >= 0 on a few atoms (c >= 0, A >= 0, A has m <= 3 rows),
    by enumeration of basic solutions (an optimal vertex has support <= m).
    Every candidate is made exactly feasible (negative parts dropped, then scaled by 1/max(1, max A mu)), so the
    returned value is the objective of a feasible point, i.e. a valid lower bound whatever the rounding."""
    c = np.asarray(c, float); A = np.atleast_2d(np.asarray(A, float)); m, n = A.shape
    s = np.maximum(A.max(axis=0), 1e-300)            # column scaling: nu_k = s_k mu_k, scaled A has entries <= 1
    As, cs = A / s, c / s
    best = 0.0
    for k in range(1, m + 1):
        for T in itertools.combinations(range(m), k):
            Ss = np.array(list(itertools.combinations(range(n), k)))
            M = As[np.ix_(list(T), range(n))][:, Ss].transpose(1, 0, 2)     # (nS, k, k)
            with np.errstate(all='ignore'):
                det_ok = np.abs(np.linalg.det(M)) > 1e-14
                if not det_ok.any():
                    continue
                X = np.zeros((len(Ss), k))
                X[det_ok] = np.linalg.solve(M[det_ok], np.ones((det_ok.sum(), k, 1)))[..., 0]
            X = np.where(np.isfinite(X), np.maximum(X, 0.0), 0.0)
            nu = np.zeros((len(Ss), n)); np.put_along_axis(nu, Ss, X, axis=1)
            load = (As @ nu.T).max(axis=0); nu = nu / np.maximum(load, 1.0)[:, None]
            val = (nu * cs).sum(axis=1).max()
            best = max(best, float(val))
    return best

D, v, R, kap, y = 0.18, 1.0, [2.0, 1.0], [0.01, 0.1], 1.0
B1 = {1.0: 15.390597961942369}
W0 = {1.0: 0.42692700390894306}

def wgrid(extra=()):
    g = [np.array([0.0]), np.logspace(-5, 3, 4000), W0[1.0] * (1 + np.linspace(-0.05, 0.05, 2001))]
    g += [np.asarray(e) for e in extra]
    return np.unique(np.concatenate(g))

def prior(w, beta, tc):
    return (1 + (tc * w) ** 2) ** beta

def G12(b, w, nu=1.0):
    return gamma(b, w, D, v, R, kap, y, nu)

def golden(f, lo, hi, n0=41, it=70):
    us = np.linspace(lo, hi, n0); fs = np.array([f(u) for u in us]); i = int(np.argmin(fs))
    a, c = us[max(i - 1, 0)], us[min(i + 1, n0 - 1)]
    g = 0.5 * (np.sqrt(5) - 1)
    x1, x2 = c - g * (c - a), a + g * (c - a); f1, f2 = f(x1), f(x2)
    for _ in range(it):
        if f1 < f2: c, x2, f2 = x2, x1, f1; x1 = c - g * (c - a); f1 = f(x1)
        else: a, x1, f1 = x1, x2, f2; x2 = a + g * (c - a); f2 = f(x2)
    cand = [(fs[i], us[i]), (f1, x1), (f2, x2)]
    return min(cand)

def two_channel(G1, G2, T, w, E, d1, d2, lo=-40, hi=60):
    """returns (e_upper, e_lower, l1, l2, l0).  d = None removes that channel."""
    A1, A2, TT = np.abs(G1) ** 2, np.abs(G2) ** 2, np.abs(T) ** 2
    def V(l1, l2):
        return E ** 2 * max(np.max((TT - l1 * A1 - l2 * A2) / w), 0.0) + l1 * (d1 or 0) ** 2 + l2 * (d2 or 0) ** 2
    if d2 is None:
        inner = lambda u2: golden(lambda u1: V(np.exp(u1), 0.0), lo, hi)
        val, u1 = inner(None); l1, l2 = np.exp(u1), 0.0
    elif d1 is None:
        val, u2 = golden(lambda u2: V(0.0, np.exp(u2)), lo, hi); l1, l2 = 0.0, np.exp(u2)
    else:
        def outer(u2):
            return golden(lambda u1: V(np.exp(u1), np.exp(u2)), lo, hi, n0=31, it=60)[0]
        val, u2 = golden(outer, lo, hi, n0=31, it=60)
        _, u1 = golden(lambda u1: V(np.exp(u1), np.exp(u2)), lo, hi, n0=31, it=60)
        l1, l2 = np.exp(u1), np.exp(u2)
        # the l_i = 0 faces
        for (a, bb) in [(0.0, None), (None, 0.0)]:
            if a == 0.0: vv, uu = golden(lambda u: V(0.0, np.exp(u)), lo, hi); cand = (vv, 0.0, np.exp(uu))
            else: vv, uu = golden(lambda u: V(np.exp(u), 0.0), lo, hi); cand = (vv, np.exp(uu), 0.0)
            if cand[0] < val: val, l1, l2 = cand
    l0 = max(np.max((TT - l1 * A1 - l2 * A2) / w), 0.0)
    # primal lower bound: small LP on near-active points (scaled atoms)
    slack = (TT - l1 * A1 - l2 * A2) / w
    idx = np.argsort(-slack)[:60]
    cols = []
    for k in idx:
        cols.append(k)
    cols = np.array(cols)
    c = (E ** 2) * TT[cols] / w[cols]
    rows = [np.ones(len(cols))]
    for A, d in [(A1, d1), (A2, d2)]:
        if d is not None:
            rows.append(E ** 2 * A[cols] / (w[cols] * d ** 2))
    # exact basic-solution enumeration on the atoms: a valid lower bound
    lower = np.sqrt(max(atoms_lp_max(c, np.array(rows)), 0.0))
    return np.sqrt(val), lower, l1, l2, l0

def refine_check(Gfun, b, T_fun, w_base, beta, tc, E, d1, d2, l1, l2):
    """dual value with l0 recomputed on a 4x refined grid (upper bound robust to grid)."""
    wr = np.unique(np.concatenate([w_base, 0.5 * (w_base[1:] + w_base[:-1]), 0.25 * (3 * w_base[1:] + w_base[:-1]), 0.25 * (w_base[1:] + 3 * w_base[:-1])]))
    g1, g2 = Gfun(b, wr); pw = prior(wr, beta, tc); TT = np.abs(T_fun(wr)) ** 2
    l0 = max(np.max((TT - l1 * np.abs(g1) ** 2 - l2 * np.abs(g2) ** 2) / pw), 0.0)
    return np.sqrt(l0 * E ** 2 + l1 * (d1 or 0) ** 2 + l2 * (d2 or 0) ** 2)

def edau_local(b, d, beta=1.0, tc=1.0, E=1.0, nu=1.0):
    """single-channel daughter error with a local frequency grid around the near-zero (as in near_blind_band_local)."""
    b1, w0 = B1[nu], W0[nu]
    G2 = lambda bb, ww: G12(bb, np.atleast_1d(ww), nu)[1]
    hb, hw = 1e-7 * b1, 1e-9
    A = (G2(b1 + hb, w0)[0] - G2(b1 - hb, w0)[0]) / (2 * hb)
    Bd = (G2(b1, w0 + hw)[0] - G2(b1, w0 - hw)[0]) / (2 * hw)
    x = b - b1
    dws = -(A * x * np.conj(Bd)).real / abs(Bd) ** 2; sc = max(abs(x) * abs(A) / abs(Bd), 1e-15)
    wl = w0 + dws + sc * np.concatenate([np.linspace(-20, 20, 401), np.logspace(1.3, 6, 100), -np.logspace(1.3, 6, 100)])
    w = np.unique(np.concatenate([wgrid([w0 * (1 + np.linspace(-0.01, 0.01, 20001))]), wl[wl > 0]]))
    g2 = G12(b, w, nu)[1]
    return float(e_single(g2, np.ones_like(w), prior(w, beta, tc), E, [d])[0])

def cAB(nu=1.0):
    b1, w0 = B1[nu], W0[nu]
    G2 = lambda bb, ww: G12(bb, np.atleast_1d(ww), nu)[1]
    hb, hw = 1e-7 * b1, 1e-9
    A = (G2(b1 + hb, w0)[0] - G2(b1 - hb, w0)[0]) / (2 * hb)
    Bd = (G2(b1, w0 + hw)[0] - G2(b1, w0 - hw)[0]) / (2 * hw)
    return abs((A * np.conj(Bd)).imag) / abs(Bd), A, Bd

def pulse_hat(w, P=24.0, n=4001):
    """Fourier transform of f(t) = sin^2(pi t / P) on [0, P] (typical input, as E5)."""
    t = np.linspace(0, P, n); f = np.sin(np.pi * t / P) ** 2
    out = np.empty(len(w), complex)
    for k0 in range(0, len(w), 500):
        ww = w[k0:k0 + 500]
        out[k0:k0 + 500] = np.trapezoid(f[None, :] * np.exp(-1j * ww[:, None] * t[None, :]), t, axis=1)
    return out

def l2w(x, w):
    """L2(R) norm of an even-modulus function sampled on w >= 0 (sorted): sqrt(2 int_0^inf |x|^2)."""
    return np.sqrt(2 * np.trapezoid(np.abs(x) ** 2, w))
