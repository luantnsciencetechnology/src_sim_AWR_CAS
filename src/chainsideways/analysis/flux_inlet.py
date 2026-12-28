"""Two-layer flux (Robin) inlet symbol: closed form of the transfer-symbol lemma (iii) and an independent brute-force solve
of the 3m x 3m boundary/interface system."""
import mpmath as mp
from .mpsymbol import Layer, lam_of, matfun_bidiag, lower_inv


def closed_robin(w, nu, L1, L2, a, xs):
    lam = lam_of(w, nu); p1, p2 = L1.p(lam), L2.p(lam); c1, c2 = L1.c(), L2.c()
    eta = L2.phi * L2.D / (L1.phi * L1.D)
    M2 = matfun_bidiag(L2.mum, p2, c2)
    Cm = matfun_bidiag(lambda z: L1.Cfun(-a, z), p1, c1)
    Sm = matfun_bidiag(lambda z: L1.Sfun(-a, z), p1, c1)
    zS = matfun_bidiag(lambda z: z / L1.D * L1.Sfun(-a, z), p1, c1)      # (P1/D1) S
    W = Cm + eta * Sm * M2
    Wp = zS + eta * (Cm + (L1.v / L1.D) * Sm) * M2
    WR = L1.v * W - L1.D * Wp
    X = lower_inv(WR) * L1.v
    out = []
    for x in xs:
        E2 = matfun_bidiag(lambda z: mp.exp((x - a) * L2.mum(z)), p2, c2)
        G = E2 * X
        out.append([G[i, 0] for i in range(L1.m)])
    return out, WR

def brute_robin(w, nu, L1, L2, a, xs):
    lam = lam_of(w, nu); m = L1.m
    def A(L):
        P = L.P(lam); M = mp.zeros(2 * m, 2 * m)
        for i in range(m):
            M[i, m + i] = 1; M[m + i, m + i] = L.v / L.D
            for j in range(m): M[m + i, j] = P[i, j] / L.D
        return M
    A1, A2 = A(L1), A(L2)
    E, V = mp.eig(A2); idx = [i for i in range(2 * m) if mp.re(E[i]) < 0]; assert len(idx) == m
    Ea = mp.expm(A1 * a); s = L1.phi * L1.D / (L2.phi * L2.D)
    n = 3 * m; M = mp.zeros(n, n); rhs = mp.zeros(n, 1)
    for r in range(m):                       # Robin rows on Y0
        M[r, r] = L1.v; M[r, m + r] = -L1.D
    rhs[0] = L1.v
    for r in range(m):                       # interface rows
        for c in range(2 * m):
            M[m + r, c] = Ea[r, c]; M[2 * m + r, c] = s * Ea[m + r, c]
        for c in range(m):
            M[m + r, 2 * m + c] = -V[r, idx[c]]; M[2 * m + r, 2 * m + c] = -V[m + r, idx[c]]
    z = mp.lu_solve(M, rhs)
    return [[sum(V[i, idx[j]] * mp.exp(E[idx[j]] * (x - a)) * z[2 * m + j] for j in range(m)) for i in range(m)] for x in xs]

