# Matrix transfer symbol in arbitrary precision (second, independent implementation).
# Layer j: D_j c'' - v_j c' = P_j(w) c,  P_j lower bidiagonal,
#   (P_j)_ss = R_sj * lam + kap_sj,  lam = tau^(nu-1) (i w)^nu,  (P_j)_{s,s-1} = -q_sj,  q_sj = y_{s-1} kap_{s-1,j}.
# Interface at x=a: c continuous, phi1 D1 c'(a-) = phi2 D2 c'(a+).  c(0)=f e1, decay at infinity.
# Transfer-symbol lemma:  Gamma(b) = E2(b-a) W^{-1} e1,
#   W = C(-a;P1) + eta S(-a;P1) M2,  M2 = mu2^-(P2),  eta = phi2 D2/(phi1 D1),  E2(s)=exp(s mu2^-(P2)).
import mpmath as mp

def lam_of(w, nu, tau=1):
    w = mp.mpf(w)
    if w == 0:
        return mp.mpc(0)
    return mp.mpf(tau)**(nu-1) * (mp.mpc(0, w))**nu   # principal power

class Layer:
    def __init__(self, D, v, phi, R, kap, y):
        self.D, self.v, self.phi = mp.mpf(D), mp.mpf(v), mp.mpf(phi)
        self.R = [mp.mpf(r) for r in R]; self.kap = [mp.mpf(k) for k in kap]; self.y = [mp.mpf(t) for t in y]
        self.m = len(R)
    def p(self, lam):
        return [self.R[s]*lam + self.kap[s] for s in range(self.m)]
    def c(self):  # subdiagonal entries c_s = P_{s,s-1} = -q_s, s=1..m-1 (0-based)
        return [None] + [-self.y[s-1]*self.kap[s-1] for s in range(1, self.m)]
    def P(self, lam):
        m = self.m; M = mp.zeros(m, m); pp = self.p(lam); cc = self.c()
        for s in range(m):
            M[s, s] = pp[s]
            if s > 0: M[s, s-1] = cc[s]
        return M
    def mum(self, z):
        return (self.v - mp.sqrt(self.v**2 + 4*self.D*z))/(2*self.D)
    def mup(self, z):
        return (self.v + mp.sqrt(self.v**2 + 4*self.D*z))/(2*self.D)
    def Cfun(self, s, z):
        a, b = self.mup(z), self.mum(z)
        return (a*mp.exp(s*b) - b*mp.exp(s*a))/(a-b)
    def Sfun(self, s, z):
        a, b = self.mup(z), self.mum(z)
        return (mp.exp(s*a) - mp.exp(s*b))/(a-b)

def divdiff(g, pts, dg=None):
    """divided difference g[p_0..p_n]; distinct points (recursive, high precision);
    if all points equal and dg given (list of derivatives up to order n), use confluent formula."""
    n = len(pts)
    if n == 1: return g(pts[0])
    if all(mp.almosteq(p, pts[0], 1e-40) for p in pts) and dg is not None:
        return dg[n-1](pts[0]) / mp.factorial(n-1)
    return (divdiff(g, pts[1:], dg) - divdiff(g, pts[:-1], dg)) / (pts[-1] - pts[0])

def matfun_bidiag(g, pp, cc, dg=None):
    """g(P) for lower bidiagonal P (diag pp, subdiag cc[s]=P[s,s-1]) via
    g(P)_{ik} = (prod_{s=k+1}^i c_s) g[p_k..p_i]   (transfer-symbol lemma, resolvent formula)."""
    m = len(pp); G = mp.zeros(m, m)
    for i in range(m):
        for k in range(i+1):
            pr = mp.mpf(1)
            for s in range(k+1, i+1): pr *= cc[s]
            G[i, k] = pr * divdiff(g, pp[k:i+1], dg)
    return G

def lower_inv(Wm):
    m = Wm.rows; X = mp.zeros(m, m)
    for i in range(m):
        X[i, i] = 1/Wm[i, i]
        for k in range(i):
            X[i, k] = -sum(Wm[i, l]*X[l, k] for l in range(k, i)) / Wm[i, i]
    return X

def symbol(w, nu, L1, L2, a, xs, tau=1):
    """returns list of vectors Gamma(x) (m-vector) for x in xs; closed formula of transfer-symbol lemma."""
    lam = lam_of(w, nu, tau)
    p1, p2 = L1.p(lam), L2.p(lam); c1, c2 = L1.c(), L2.c()
    eta = L2.phi*L2.D/(L1.phi*L1.D)
    M2 = matfun_bidiag(L2.mum, p2, c2)
    def Wx(x):
        Cm = matfun_bidiag(lambda z: L1.Cfun(x-a, z), p1, c1)
        Sm = matfun_bidiag(lambda z: L1.Sfun(x-a, z), p1, c1)
        return Cm + eta*Sm*M2
    Winv = lower_inv(Wx(0))
    out = []
    for x in xs:
        if x >= a:
            E2 = matfun_bidiag(lambda z: mp.exp((x-a)*L2.mum(z)), p2, c2)
            G = E2*Winv
        else:
            G = Wx(x)*Winv
        out.append([G[i, 0] for i in range(L1.m)])
    return out

def brute(w, nu, L1, L2, a, xs, tau=1):
    """independent check: first-order 2m system, expm in layer 1, eigen-decomposition (decaying subspace) in layer 2."""
    lam = lam_of(w, nu, tau); m = L1.m
    def A(L):
        P = L.P(lam); M = mp.zeros(2*m, 2*m)
        for i in range(m):
            M[i, m+i] = 1; M[m+i, m+i] = L.v/L.D
            for j in range(m): M[m+i, j] = P[i, j]/L.D
        return M
    A1, A2 = A(L1), A(L2)
    E, V = mp.eig(A2)
    idx = [i for i in range(2*m) if mp.re(E[i]) < 0]; assert len(idx) == m
    Ea = mp.expm(A1*a); s = L1.phi*L1.D/(L2.phi*L2.D)
    M = mp.zeros(2*m, 2*m); rhs = mp.zeros(2*m, 1)
    for r in range(m):
        for c in range(m):
            M[r, c] = Ea[r, m+c]; M[m+r, c] = s*Ea[m+r, m+c]
            M[r, m+c] = -V[r, idx[c]]; M[m+r, m+c] = -V[m+r, idx[c]]
        rhs[r] = -Ea[r, 0]; rhs[m+r] = -s*Ea[m+r, 0]
    z = mp.lu_solve(M, rhs)
    Y0 = mp.zeros(2*m, 1); Y0[0] = 1
    for i in range(m): Y0[m+i] = z[i]
    out = []
    for x in xs:
        if x <= a:
            Y = mp.expm(A1*x)*Y0; out.append([Y[i] for i in range(m)])
        else:
            out.append([sum(V[i, idx[j]]*mp.exp(E[idx[j]]*(x-a))*z[m+j] for j in range(m)) for i in range(m)])
    return out
