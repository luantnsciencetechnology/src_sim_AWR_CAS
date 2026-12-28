"""Arbitrary-precision transfer symbol Gamma(x, omega) (vector, species 0..m-1) for the two-layer chain.

Method (bidiagonal-function lemma): P_j(omega) lower bidiagonal; every matrix function is evaluated by the
Opitz formula  f(P)_{ik} = prod_{l=k+1}^{i} P_{l,l-1} * f[p_k,...,p_i]  (divided differences, with the
confluent / near-confluent branch handled by derivatives and by raising the working precision).
Stable 'multiple-reflection' representation (no exponentially large factors):
    c(a) = T_I (I - Q Rf)^{-1} E^-(a) e_1,   Gamma(b) = exp((b-a) mu_2^-(P_2)) c(a),
    H = M1+ - K M2,  Rf = H^{-1}(M1- - K M2),  T_I = H^{-1}(M1+ - M1-),  Q = exp(-a sqrt(v1^2+4 D1 P1)/D1).
Working precision: dps chosen from |omega| (see dps_for) -- range is handled by mpmath exponents,
cancellation only near confluent nodes, where precision is raised locally.
"""
import mpmath as mp
from .model import Params


def dps_for(omega, base=30):
    """precision rule: base digits + extra for large |omega| (divided differences of nodes with
    |p_i - p_j| ~ |omega|^nu against magnitudes ~ |omega|^nu are benign; we add log10 margin)."""
    w = abs(float(omega))
    extra = 0 if w < 1 else int(5 * mp.log10(w + 1))
    return base + extra


# ---------------------------------------------------------------- divided differences
def divdiff(f, nodes, dps_extra=10):
    """f[z_0,...,z_n] for analytic f, robust to (near-)coincident nodes."""
    z = list(nodes)
    n = len(z) - 1
    if n == 0:
        return f(z[0])
    # pick the farthest pair as endpoints
    best = (0, n, -1)
    for i in range(n + 1):
        for j in range(i + 1, n + 1):
            d = abs(z[i] - z[j])
            if d > best[2]:
                best = (i, j, d)
    i0, i1, dmax = best
    scale = max(abs(t) for t in z) + 1
    if dmax == 0 or dmax < mp.mpf(10) ** (-mp.mp.dps + 5) * scale:
        # all nodes equal: f^{(n)}(z)/n!
        zc = sum(z) / len(z)
        return mp.diff(f, zc, n) / mp.factorial(n)
    rest = [z[k] for k in range(n + 1) if k not in (i0, i1)]
    left = [z[i0]] + rest
    right = rest + [z[i1]]
    extra = int(max(0, mp.log10(scale / dmax))) * n + dps_extra
    with mp.workdps(mp.mp.dps + extra):
        val = (divdiff(f, right) - divdiff(f, left)) / (z[i1] - z[i0])
    return +val


# ---------------------------------------------------------------- lower-triangular helpers
def Pmat(p, j, pr: Params, omega):
    """P_j(omega): diag R s + kap, subdiag -q."""
    m = pr.m
    s = mp.mpf(pr.tau) ** (pr.nu - 1) * (mp.mpc(0, omega)) ** pr.nu if omega != 0 else mp.mpf(0)
    P = mp.zeros(m, m)
    q = pr.q(j)
    for i in range(m):
        P[i, i] = mp.mpf(pr.R[j][i]) * s + mp.mpf(pr.kap[j][i])
        if i > 0:
            P[i, i - 1] = -mp.mpf(q[i])
    return P


def matfun_bidiag(P, f):
    m = P.rows
    F = mp.zeros(m, m)
    diag = [P[i, i] for i in range(m)]
    for i in range(m):
        for k in range(i + 1):
            prod = mp.mpf(1)
            for l in range(k + 1, i + 1):
                prod *= P[l, l - 1]
            if prod == 0 and i > k:
                continue
            F[i, k] = prod * divdiff(f, diag[k:i + 1])
    return F


def lt_solve(L, B):
    """solve L X = B, L lower triangular (B matrix or vector)."""
    m = L.rows
    cols = B.cols
    X = mp.zeros(m, cols)
    for c in range(cols):
        for i in range(m):
            s = B[i, c]
            for j in range(i):
                s -= L[i, j] * X[j, c]
            X[i, c] = s / L[i, i]
    return X


# ---------------------------------------------------------------- scalar functions
def _sq(D, v):
    D = mp.mpf(D); v = mp.mpf(v)
    return lambda z: mp.sqrt(v * v + 4 * D * z)


def mu_minus(D, v):
    D = mp.mpf(D); v = mp.mpf(v); sq = _sq(D, v)
    return lambda z: (v - sq(z)) / (2 * D)


def mu_plus(D, v):
    D = mp.mpf(D); v = mp.mpf(v); sq = _sq(D, v)
    return lambda z: (v + sq(z)) / (2 * D)


# ---------------------------------------------------------------- the symbol
def Gamma(x, omega, pr: Params, dps=None):
    """vector (m) Gamma(x, omega) = c_hat(x, omega) for unit inlet f_hat = 1.  x >= 0."""
    omega = mp.mpf(omega)
    with mp.workdps(dps or dps_for(omega)):
        m = pr.m
        a = mp.mpf(pr.a); x = mp.mpf(x)
        D1, v1, D2, v2 = (mp.mpf(t) for t in (pr.D[0], pr.v[0], pr.D[1], pr.v[1]))
        P1 = Pmat(None, 0, pr, omega)
        P2 = Pmat(None, 1, pr, omega)
        e1 = mp.zeros(m, 1); e1[0] = 1
        mu2m = mu_minus(D2, v2)
        if a == 0:
            T = matfun_bidiag(P2, lambda z: mp.exp(x * mu2m(z)))
            return [T[i, 0] for i in range(m)]
        K = mp.mpf(pr.K)
        mu1p, mu1m, sq1 = mu_plus(D1, v1), mu_minus(D1, v1), _sq(D1, v1)
        Mp = matfun_bidiag(P1, mu1p)
        Mm = matfun_bidiag(P1, mu1m)
        Sq = matfun_bidiag(P1, lambda z: sq1(z) / D1)
        Q = matfun_bidiag(P1, lambda z: mp.exp(-a * sq1(z) / D1))
        Ema = matfun_bidiag(P1, lambda z: mp.exp(a * mu1m(z)))
        M2 = matfun_bidiag(P2, mu2m)
        H = Mp - K * M2
        Rf = lt_solve(H, Mm - K * M2)
        TI = lt_solve(H, Sq)
        Y = lt_solve(mp.eye(m) - Q * Rf, Ema * e1)          # Y = (I - Q Rf)^{-1} E^-(a) e1
        if x >= a:
            ca = TI * Y
            T2 = matfun_bidiag(P2, lambda z: mp.exp((x - a) * mu2m(z)))
            c = T2 * ca
        else:
            # c(x) = E^-(x) e1 + exp(x mu- - a mu+)(P1) Rf Y - exp((x-a) mu+)(P1) Rf Y
            Ex = matfun_bidiag(P1, lambda z: mp.exp(x * mu1m(z)))
            G1 = matfun_bidiag(P1, lambda z: mp.exp(x * mu1m(z) - a * mu1p(z)))
            G2 = matfun_bidiag(P1, lambda z: mp.exp((x - a) * mu1p(z)))
            RY = Rf * Y
            c = Ex * e1 + G1 * RY - G2 * RY
        return [c[i, 0] for i in range(m)]


def Gamma_brute(x, omega, pr: Params, dps=80):
    """reference: 2m x 2m first-order system, expm in layer 1, mp.eig-free (layer 2 via matfun).
    Only for moderate |omega| (exponentially large entries need dps ~ a*Re(mu+)/ln10)."""
    with mp.workdps(dps):
        omega = mp.mpf(omega)
        m = pr.m
        a = mp.mpf(pr.a); x = mp.mpf(x)
        D1, v1, D2, v2 = (mp.mpf(t) for t in (pr.D[0], pr.v[0], pr.D[1], pr.v[1]))
        P1 = Pmat(None, 0, pr, omega); P2 = Pmat(None, 1, pr, omega)
        A1 = mp.zeros(2 * m, 2 * m)
        for i in range(m):
            A1[i, m + i] = 1
            A1[m + i, m + i] = v1 / D1
            for j in range(m):
                A1[m + i, j] = P1[i, j] / D1
        E = mp.expm(A1 * a)
        M2 = matfun_bidiag(P2, mu_minus(D2, v2))
        K = mp.mpf(pr.K)
        E11 = E[0:m, 0:m]; E12 = E[0:m, m:2 * m]; E21 = E[m:2 * m, 0:m]; E22 = E[m:2 * m, m:2 * m]
        e1 = mp.zeros(m, 1); e1[0] = 1
        z = mp.lu_solve(E22 - K * M2 * E12, K * M2 * E11 * e1 - E21 * e1)
        ca = E11 * e1 + E12 * z
        T2 = matfun_bidiag(P2, lambda zz: mp.exp((x - a) * mu_minus(D2, v2)(zz)))
        c = T2 * ca
        return [c[i, 0] for i in range(m)]
