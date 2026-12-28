# Fastest-path theorem, numerical check of the leading term: Gamma_i(b,w) ~ sigma^{2-2i} e^{chi} e^{-sigma theta*} L_i, L_i = e_i^T Pi2_{s2} A'^{-1} Pi1_{s1} e1
from _paths import RESDIR, SCRIPTS, DATA
import mpmath as mp, sys, itertools, random
from mpsymbol import *

def Nmat(L):   # N_j = diag(R) + subdiag(-q)
    m = L.m; N = mp.zeros(m, m); cc = L.c()
    for s in range(m):
        N[s, s] = L.R[s]
        if s > 0: N[s, s-1] = cc[s]
    return N
def fN(L, g):
    return matfun_bidiag(g, list(L.R), L.c())
def proj(L, s):
    Rs = L.R
    g = lambda z: mp.fprod([(z-Rs[t])/(Rs[s]-Rs[t]) for t in range(L.m) if t != s])
    return fN(L, g)
def leading(L1, L2, a, b, i):
    """returns (theta*, (s1,s2), L_i, ties) for target component i (1-based)"""
    r = lambda L, s: mp.sqrt(L.R[s]/L.D)
    costs = {(s1, s2): a*r(L1, s1) + (b-a)*r(L2, s2) for s1 in range(i) for s2 in range(s1, i)}
    best = min(costs, key=costs.get); th = costs[best]
    ties = [k for k in costs if k != best and abs(costs[k]-th) < 1e-12]
    eta = L2.phi*L2.D/(L1.phi*L1.D)
    Ap = (mp.eye(L1.m) + eta*mp.sqrt(L1.D/L2.D)*fN(L1, lambda z: z**-0.5)*fN(L2, lambda z: mp.sqrt(z)))/2
    Li = (proj(L2, best[1])*lower_inv(Ap)*proj(L1, best[0]))[i-1, 0]
    return th, best, Li, ties

def run(name, L1, L2, a, b, nu, ws, tau=1):
    m = L1.m
    print("--- case %s (nu=%s, a=%s, b=%s) ---" % (name, nu, a, b))
    chi = a*L1.v/(2*L1.D) + (b-a)*L2.v/(2*L2.D)
    for i in range(1, m+1):
        th, best, Li, ties = leading(L1, L2, a, b, i)
        print("  i=%d: theta*=%s, optimal path (s1,s2)=%s, ties=%s, L_i=%s" % (i, mp.nstr(th, 8), (best[0]+1, best[1]+1), ties, mp.nstr(Li, 8)))
        for w in ws:
            sig = mp.mpf(tau)**((nu-1)/2)*(mp.mpc(0, w))**(nu/2)
            mp.mp.dps = int(40 + float(abs(sig)*th)/2.3*0.3)
            G = symbol(w, nu, L1, L2, a, [b], tau)[0][i-1]
            pred = sig**(2-2*i)*mp.exp(chi - sig*th)*Li
            kap = mp.re(sig)
            print("     w=%8.0e: -ln|G|/kappa = %s  (theta*=%s); |G/pred - 1| = %s ; |G/pred-1|*|sigma| = %s"
                  % (w, mp.nstr(-mp.log(abs(G))/kap, 8), mp.nstr(th, 8), mp.nstr(abs(G/pred-1), 3), mp.nstr(abs(G/pred-1)*abs(sig), 3)))
            mp.mp.dps = 40

mp.mp.dps = 40
ws = [1e2, 1e3, 1e4, 1e5]
# Case A: switch at the interface (parent fast in layer 1, daughter fast in layer 2)
L1 = Layer(D=1.0, v=0.5, phi=0.4, R=[1.0, 3.0], kap=[0.2, 0.1], y=[0.8])
L2 = Layer(D=2.0, v=0.5*0.4/0.3, phi=0.3, R=[3.0, 1.0], kap=[0.1, 0.05], y=[0.8])
run("A (switch at a)", L1, L2, 2.0, 5.0, 1.0, ws)
run("A (switch at a)", L1, L2, 2.0, 5.0, 0.7, ws)
# Case B: daughter fast in both layers
L1 = Layer(D=1.0, v=0.5, phi=0.4, R=[3.0, 1.0], kap=[0.2, 0.1], y=[0.8])
L2 = Layer(D=2.0, v=0.5*0.4/0.3, phi=0.3, R=[3.0, 1.5], kap=[0.1, 0.05], y=[0.8])
run("B (daughter fastest throughout)", L1, L2, 2.0, 5.0, 0.8, ws)
# Case C: m=3, path (1 in layer 1, 3 in layer 2)
L1 = Layer(D=1.0, v=0.5, phi=0.4, R=[1.0, 2.0, 4.0], kap=[0.2, 0.1, 0.3], y=[0.8, 0.6])
L2 = Layer(D=1.5, v=0.5*0.4/0.35, phi=0.35, R=[4.0, 2.5, 1.2], kap=[0.1, 0.05, 0.02], y=[0.8, 0.6])
run("C (m=3)", L1, L2, 2.0, 4.0, 0.9, [1e2, 1e3, 1e4])

# random search: can the interface conversion coefficient vanish when the switching path is the unique optimum? (m=3,4)
random.seed(7); mins = {}
for trial in range(3000):
    m = random.choice([3, 4])
    def rl(D, phi, v):
        return Layer(D=D, v=v, phi=phi, R=[random.uniform(1, 6) for _ in range(m)], kap=[random.uniform(0.01, 1) for _ in range(m)], y=[random.uniform(0.1, 1) for _ in range(m-1)])
    D1, D2 = random.uniform(0.2, 5), random.uniform(0.2, 5); p1, p2 = random.uniform(0.2, 0.5), random.uniform(0.2, 0.5)
    L1 = rl(D1, p1, 1.0); L2 = rl(D2, p2, p1/p2)
    a, b = random.uniform(0.5, 5), None; b = a + random.uniform(0.5, 5)
    for i in range(2, m+1):
        th, best, Li, ties = leading(L1, L2, a, b, i)
        if best[0] < best[1]:
            # normalise by the product of the two always-nonzero eigenvector factors
            key = (m, i, best[0]+1, best[1]+1)
            nrm = abs(Li)/max(abs((proj(L2, best[1]))[i-1, best[1]]), 1e-300)/abs(proj(L1, best[0])[best[0], 0])
            mins[key] = min(mins.get(key, mp.inf), nrm)
print("random m=3,4 (3000 draws): min over draws of |tau_{s2 s1}| (normalised) for unique switching optima:")
for k in sorted(mins): print("   (m,i,s1,s2)=%s : %s" % (k, mp.nstr(mins[k], 3)))
