"""One homogeneous layer, m = 2 (parent, daughter), double precision:
symbol (Dirichlet or flux inlet), exact single-channel optimal error via the upper concave envelope,
and the exact worst case of a multiplier method (worst-case lemma).
Conventions: lam = tau^(nu-1) (i w)^nu, p_i = R_i lam + kap_i, q = y kap_1; w0(w) = (1+(tc w)^2)^beta (squared prior weight)."""
import numpy as np

def lam(w, nu, tau=1.0):
    w = np.asarray(w, dtype=float)
    return tau ** (nu - 1) * np.where(w == 0, 0, (1j * w) ** nu)

def mum(z, D, v):
    return (v - np.sqrt(v * v + 4 * D * z)) / (2 * D)

def gamma(b, w, D, v, R, kap, y, nu, tau=1.0, robin=False, Pfun=None):
    """returns (Gamma_1, Gamma_2) at depth b on frequency array w.
    Pfun(w) -> (p1, p2, c21) overrides the additive model (c21 = P_21, e.g. tempered)."""
    if Pfun is None:
        s = lam(w, nu, tau); p1 = R[0] * s + kap[0]; p2 = R[1] * s + kap[1]; c21 = -y * kap[0] + 0 * s
    else:
        p1, p2, c21 = Pfun(w)
    def h(z):
        out = np.exp(b * mum(z, D, v))
        if robin: out = out * 2 * v / (v + np.sqrt(v * v + 4 * D * z))
        return out
    h1, h2 = h(p1), h(p2)
    dp = p2 - p1
    small = np.abs(dp) < 1e-9 * (np.abs(p1) + 1)
    with np.errstate(all='ignore'):
        dd = np.where(small, 0, (h2 - h1) / np.where(small, 1, dp))
        # confluent branch: h'(p) = h(p) * b * mu'(p) (+ Robin factor derivative ignored: only used if small)
        ddc = h1 * b * (-1 / np.sqrt(v * v + 4 * D * p1))
    dd = np.where(small, ddc, dd)
    return h1, c21 * dd

def env_value(x, y, t):
    """max_{s<=t} H(s), H = upper concave hull of points (x_k, y_k)  (exact value of the grid LP with one channel)."""
    o = np.argsort(x); x = x[o]; y = y[o]
    # keep, for equal x, the largest y
    hull = []
    for xi, yi in zip(x, y):
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (yi - y1) - (y2 - y1) * (xi - x1) >= 0: hull.pop()   # middle point not above chord
            else: break
        hull.append((xi, yi))
    hx = np.array([h[0] for h in hull]); hy = np.array([h[1] for h in hull])
    return hx, hy

def env_eval(hx, hy, t):
    t = np.atleast_1d(t); out = np.empty(len(t))
    for j, tj in enumerate(t):
        if tj < hx[0]: out[j] = 0.0; continue          # no point with x <= t: value 0 only if hx[0]>t (cannot happen with w=0? keep)
        k = np.searchsorted(hx, tj, side='right') - 1
        val = hy[k] if k == len(hx) - 1 else hy[k] + (hy[k + 1] - hy[k]) * (tj - hx[k]) / (hx[k + 1] - hx[k])
        out[j] = max(val, hy[:k + 1].max())
    return out

def e_single(G, T, w0, E, deltas):
    """exact grid optimal error for one channel: e^2 = E^2 * envelope(delta^2/E^2)."""
    x = np.abs(G) ** 2 / w0; y = np.abs(T) ** 2 / w0
    hx, hy = env_value(x, y, None)
    return E * np.sqrt(env_eval(hx, hy, (np.asarray(deltas) / E) ** 2))

def dual_single(G, T, w0, E, d):
    """supporting line at t = d^2/E^2: returns (l0, l) with l0 w0 + l |G|^2 >= |T|^2 on the grid."""
    x = np.abs(G) ** 2 / w0; y = np.abs(T) ** 2 / w0; t = (d / E) ** 2
    hx, hy = env_value(x, y, None)
    k = np.searchsorted(hx, t, side='right') - 1
    kmax = int(np.argmax(hy))
    if k >= kmax or k == len(hx) - 1:
        return hy[min(kmax, len(hy) - 1)], 0.0
    lslope = (hy[k + 1] - hy[k]) / (hx[k + 1] - hx[k]); l0 = hy[k] - lslope * hx[k]
    return l0, lslope

def method_alpha(G, T, w0, E, d):
    l0, l = dual_single(G, T, w0, E, d)
    with np.errstate(all='ignore'):
        a = T * l * np.conj(G) / (l0 * w0 + l * np.abs(G) ** 2)
    return np.nan_to_num(a)

def worst_case(M2, N2, w0, E, d):
    """worst-case lemma: e~^2 = min{l0 E^2 + l1 d^2 : M2/(l0 w0) + N2/l1 <= 1}; 1-D search in l1."""
    n2 = N2.max()
    if n2 == 0: return E * np.sqrt(np.max(M2 / w0))
    def f(u):
        l1 = n2 * (1 + np.exp(u)); l0 = np.max(M2 / (w0 * (1 - N2 / l1))); return l0 * E ** 2 + l1 * d ** 2
    us = np.linspace(-45, 45, 1801); fs = np.array([f(u) for u in us]); i = int(np.argmin(fs))
    lo, hi = us[max(i - 1, 0)], us[min(i + 1, len(us) - 1)]
    for _ in range(80):    # golden section
        m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if f(m1) < f(m2): hi = m2
        else: lo = m1
    return np.sqrt(min(fs[i], f(0.5 * (lo + hi))))
