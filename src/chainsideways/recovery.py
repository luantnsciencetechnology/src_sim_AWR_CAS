"""Optimal recovery with vector data (optimal-recovery theorem) on a frequency grid.

`eopt`: the dual LP solved by scipy/HiGHS, kept only as an independent cross-check (experiment E1);
`eopt_cvx`: the convex elimination solver used for every reported number.

e_S^2 = min { lam0 E^2 + sum_i lam_i delta_i^2 :  lam0 w(om)^2 + sum_i lam_i |Gamma_i(om)|^2 >= |T(om)|^2 for all om },
w(om) = (1+om^2)^(beta/2).  Variables are scaled, x_k = lam_k * c_k (c_0 = E^2, c_i = delta_i^2) so the objective is sum x_k,
and each row is divided by |T|^2.  Iterative column rescaling avoids the coefficient clipping floor
(a fixed 1e12 clip produces an artificial floor e ~ 1.4e-6).
Independent check for one channel: brute force over pairs of grid points (the primal optimum is attained on
<= 2 Dirac masses, Remark after optimal-recovery theorem) -- `pair_check`.
"""
import numpy as np
from scipy.optimize import linprog


def eopt(om, T2, G2list, E, deltas, beta, iters=4, clip=1e12):
    """om grid (>=0), T2 = |T|^2 array, G2list = [|Gamma_i|^2 arrays], deltas list. Returns (e, lam dict)."""
    w2 = (1 + om ** 2) ** beta
    keep = T2 > 1e-300                        # rows with |T| = 0 (or underflow) are vacuous
    lT = np.log(T2[keep])
    def ratio(num, c):
        with np.errstate(divide="ignore"):
            return np.exp(np.minimum(np.log(num[keep]) - np.log(c) - lT, 700.0))
    cols = [ratio(w2, E ** 2)] + [ratio(g, d ** 2) for g, d in zip(G2list, deltas)]
    A = np.vstack(cols).T                     # rows: frequencies, cols: variables
    n = A.shape[1]
    scale = np.ones(n)
    x = None
    for _ in range(iters):
        As = np.clip(A * scale, 0, clip)
        r = linprog(scale, A_ub=-As, b_ub=-np.ones(As.shape[0]), bounds=[(0, None)] * n, method="highs")
        if r.status != 0:
            raise RuntimeError(r.message)
        x = r.x * scale                       # unscaled x
        val = float(np.sum(x))
        # rescale so that every variable lives at the level of the optimal value
        scale = np.maximum(x, val * 1e-9)
        scale = np.where(scale > 0, scale, 1.0)
    e = np.sqrt(np.sum(x))
    lam = {"prior": x[0] / E ** 2}
    for i, d in enumerate(deltas):
        lam[i] = x[i + 1] / d ** 2
    shares = x / np.sum(x)                    # lam_k c_k / e^2 : 'value of information'
    return e, lam, shares


def pair_check(om, T2, G2, E, delta, beta):
    """single channel: e^2 = max over measures u >= 0 with int w^2 u <= E^2, int |G|^2 u <= delta^2 of int |T|^2 u.
    Optimum on <= 2 atoms -> brute force over pairs (and singletons)."""
    w2 = (1 + om ** 2) ** beta
    a = w2 / E ** 2; g = G2 / delta ** 2; t = T2
    best = 0.0
    # singletons: u = c delta_omega, c = 1/max(a,g)
    best = max(best, np.max(t / np.maximum(a, g)))
    n = len(om)
    for i in range(n):
        # solve u_i a_i + u_j a_j = 1, u_i g_i + u_j g_j = 1
        det = a[i] * g - g[i] * a
        with np.errstate(all="ignore"):
            ui = (g - a) / det
            uj = (a[i] - g[i]) / det
        ok = (ui >= 0) & (uj >= 0) & np.isfinite(ui) & np.isfinite(uj)
        if np.any(ok):
            best = max(best, np.max((ui * t[i] + uj * t)[ok]))
    return np.sqrt(best)


def freq_grid(lo=-5, hi=4, n=3000, extra=()):
    om = np.concatenate([[0.0], np.logspace(lo, hi, n)] + [np.asarray(e) for e in extra])
    return np.unique(om)


def _golden(fun, lo, hi, tol=1e-10, maxit=200):
    g = (np.sqrt(5) - 1) / 2
    x1 = hi - g * (hi - lo); x2 = lo + g * (hi - lo)
    f1, f2 = fun(x1), fun(x2)
    for _ in range(maxit):
        if hi - lo < tol * max(1.0, abs(lo) + abs(hi)):
            break
        if f1 <= f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo); f1 = fun(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo); f2 = fun(x2)
    return (x1, f1) if f1 <= f2 else (x2, f2)


def _scan_min(fun, lo, hi, n=61):
    """robust 1-D minimization of a function unimodal (possibly with plateaus) on [lo, hi]:
    coarse scan, then golden refinement on the bracket around the best scan point."""
    us = np.linspace(lo, hi, n)
    fs = np.array([fun(u) for u in us])
    k = int(np.argmin(fs))
    a, b = us[max(k - 1, 0)], us[min(k + 1, n - 1)]
    u, fu = _golden(fun, a, b)
    return (u, fu) if fu <= fs[k] else (us[k], fs[k])


def eopt_cvx(om, T2, G2list, E, deltas, beta, decades=40, tc=1.0):
    """Same dual as `eopt`, solved by eliminating lam0 exactly:
        phi(lam) = E^2 sup_om (|T|^2 - sum lam_i |G_i|^2)_+ / w^2 + sum lam_i delta_i^2   (convex in lam),
    minimized by (nested, for |S| = 2) golden-section search in log lam (unimodal since phi is convex in lam),
    together with the boundary candidates lam_i = 0.  Robust for extreme coefficient ranges.  Prior weight w = (1+(tc om)^2)^(beta/2)."""
    w2 = (1 + (tc * om) ** 2) ** beta
    def phi(lams):
        r = T2.copy()
        for l, g in zip(lams, G2list):
            r = r - l * g
        return E ** 2 * max(0.0, float(np.max(r / w2))) + sum(l * d ** 2 for l, d in zip(lams, deltas))
    phi0 = phi([0.0] * len(G2list))
    lmax = [phi0 / d ** 2 for d in deltas]
    def min1(fix_first=None):
        # minimize over the last coordinate given the others
        def inner(prefix, k):
            hi = np.log(lmax[k]); lo = hi - decades * np.log(10)
            u, fu = _scan_min(lambda u: phi(prefix + [np.exp(u)]), lo, hi)
            f0 = phi(prefix + [0.0])
            return (0.0, f0) if f0 <= fu else (np.exp(u), fu)
        return inner
    if len(G2list) == 1:
        l1, f = min1()([], 0)
        lam = [l1]
    elif len(G2list) == 2:
        inner = min1()
        def outer(u):
            return inner([np.exp(u)], 1)[1]
        hi = np.log(lmax[0]); lo = hi - decades * np.log(10)
        u, fu = _scan_min(outer, lo, hi)
        l2a, f0 = inner([0.0], 1)
        if f0 <= fu:
            lam = [0.0, l2a]; f = f0
        else:
            lam = [np.exp(u), inner([np.exp(u)], 1)[0]]; f = fu
    else:
        raise NotImplementedError
    r = T2.copy()
    for l, g in zip(lam, G2list):
        r = r - l * g
    lam0 = max(0.0, float(np.max(r / w2)))
    x = np.array([lam0 * E ** 2] + [l * d ** 2 for l, d in zip(lam, deltas)])
    return np.sqrt(f), {"prior": lam0, **{i: l for i, l in enumerate(lam)}}, x / x.sum()


def certify(om_fine, T2f, G2f_list, E, deltas, beta, lam, e_grid, tc=1.0):
    """Certified bracket for the continuous problem: the grid value e_grid is a valid LOWER bound (a discrete measure
    on grid points is primal-feasible); scaling the grid-optimal dual lam until it is feasible on the fine grid gives an
    UPPER bound e_grid*sqrt(s), s = max(1, max_fine |T|^2/Phi_lam)  (feasibility between fine-grid points not certified)."""
    w2 = (1 + (tc * om_fine) ** 2) ** beta
    Phi = lam["prior"] * w2
    for i, g in enumerate(G2f_list):
        Phi = Phi + lam[i] * g
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(T2f > 0, T2f / Phi, 0.0)
    s = max(1.0, float(np.nanmax(r)))
    return e_grid, e_grid * np.sqrt(s)


def contact_points(om, T2, G2list, lam, beta, tol=1e-4, tc=1.0):
    """frequencies where the optimal dual constraint is (nearly) active: local minima of Phi/|T|^2 within 1+tol."""
    w2 = (1 + (tc * om) ** 2) ** beta
    Phi = lam["prior"] * w2
    for i, g in enumerate(G2list):
        Phi = Phi + lam[i] * g
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(T2 > 0, Phi / T2, np.inf)
    idx = [k for k in range(1, len(om) - 1) if r[k] <= r[k - 1] and r[k] <= r[k + 1] and r[k] < 1 + tol]
    return [(float(om[k]), float(r[k])) for k in idx]
