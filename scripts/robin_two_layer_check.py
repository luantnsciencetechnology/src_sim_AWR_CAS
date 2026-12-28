"""Two-layer flux-inlet symbol: closed form of the transfer-symbol lemma (iii)
   Gamma^R(b) = E2(b-a) W_R^{-1} v1 e1,  W_R = v1 W(0) - D1 W'(0),  W(x) = C(x-a;P1) + eta S(x-a;P1) M2,
   W'(x) = (P1/D1) S(x-a;P1) + eta [C(x-a;P1) + (v1/D1) S(x-a;P1)] M2,
against an independent brute force: 3m unknowns (Y0 = (c(0), c'(0)) in layer 1, m decaying-mode coefficients
in layer 2), m Robin rows v1 c(0) - D1 c'(0) = v1 e1, 2m interface rows (c continuous, phi1 D1 c'(a-) = phi2 D2 c'(a+)).
"""
from _paths import RESDIR, SCRIPTS, DATA
import sys
import mpmath as mp
from mpsymbol import Layer, lam_of, matfun_bidiag, lower_inv
mp.mp.dps = int(__import__('os').environ.get('DPS', 40))  # working precision (environment DPS)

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

L1 = Layer(0.30, 1.0, 0.40, [2.5, 1.2], [0.02, 0.12], [1.0, 1.0])
L2 = Layer(0.18, 1.0 * 0.40 / 0.35, 0.35, [2.0, 1.0], [0.01, 0.10], [1.0, 1.0])
L3 = Layer(0.18, 1.0, 0.40, [2.0, 1.0], [0.01, 0.10], [1.0, 1.0])
worst = 0
for (La, Lb, lab) in [(L1, L2, 'distinct layers'), (L3, L3, 'identical layers (must equal one-layer h(P)e1)')]:
    for nu in [1.0, 0.8]:
        for w in [0.0, 0.05, 0.43, 3.0]:
            xs = [12.0, 20.0, 35.0]
            G, WR = closed_robin(w, nu, La, Lb, 10.0, xs); H = brute_robin(w, nu, La, Lb, 10.0, xs)
            err = max(abs(G[k][i] - H[k][i]) / max(abs(H[k][i]), mp.mpf(10) ** -30) for k in range(3) for i in range(2))
            worst = max(worst, err)
            line = "%s nu=%.1f w=%.2f: max rel |closed-brute| = %.2e" % (lab, nu, w, float(err))
            if La is Lb:   # one-layer formula h(P) e1
                lam = lam_of(w, nu); pp = La.p(lam); cc = La.c(); b = 20.0
                h = lambda z: mp.exp(b * La.mum(z)) * 2 * La.v / (La.v + mp.sqrt(La.v ** 2 + 4 * La.D * z))
                Hm = matfun_bidiag(h, pp, cc)
                e1l = max(abs(Hm[i, 0] - G[1][i]) / abs(Hm[i, 0]) for i in range(2))
                line += "; vs one-layer h(P)e1 at b=20: %.2e" % float(e1l)
            print(line)
print("WORST", float(worst))
