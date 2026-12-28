# Identifiability proposition (i), (ii), (v), (vi): numerical checks of the spectral ratio.
from _paths import RESDIR, SCRIPTS, DATA
import mpmath as mp, sys
from mpsymbol import *
mp.mp.dps = 40
L1 = Layer(D=2.0, v=0.5, phi=0.4, R=[3, 1.2], kap=[0.05, 0.3], y=[0.7])
L2 = Layer(D=4.0, v=0.5*0.4/0.3, phi=0.3, R=[2, 1], kap=[0.01, 0.1], y=[0.7])
a, b, nu = 4.0, 8.0, 0.8
# (i) parent-only: Gamma_1 depends only on species-1 data; ratio Gamma_1(kappa)/Gamma_1(kappa') bounded, -> 1 as w->inf
L1p = Layer(D=2.0, v=0.5, phi=0.4, R=[3, 1.2], kap=[0.15, 0.9], y=[0.2])      # kappa_1 tripled in both layers, y and kappa_2 changed
L2p = Layer(D=4.0, v=0.5*0.4/0.3, phi=0.3, R=[2, 1], kap=[0.03, 0.4], y=[0.2])
mx, last = 0, None
for k in range(-60, 61):
    w = mp.mpf(10)**(k/10)
    r = symbol(w, nu, L1, L2, a, [b])[0][0]/symbol(w, nu, L1p, L2p, a, [b])[0][0]
    mx = max(mx, abs(r)); last = r
print("(i) sup_w |Gamma1(kappa)/Gamma1(kappa')| on [1e-6,1e6] = %s ; value at w=1e6: %s (-> 1)" % (mp.nstr(mx, 6), mp.nstr(last, 6)))
# (i') daughter-only invariance (y,f) -> (y/s, s f): Gamma_2 proportional to y
g1 = symbol(0.37, nu, L1, L2, a, [b])[0][1]
L1s = Layer(D=2.0, v=0.5, phi=0.4, R=[3, 1.2], kap=[0.05, 0.3], y=[0.35]); L2s = Layer(D=4.0, v=0.5*0.4/0.3, phi=0.3, R=[2, 1], kap=[0.01, 0.1], y=[0.35])
g2 = symbol(0.37, nu, L1s, L2s, a, [b])[0][1]
print("(i') Gamma2(y=0.7)/Gamma2(y=0.35) = %s (expected 2)" % mp.nstr(g1/g2, 15))
# (ii) rho(0) = ratio of steady states: solve the w=0 boundary value problem independently (brute) and compare
G0 = symbol(0, nu, L1, L2, a, [b])[0]; B0 = brute(0, nu, L1, L2, a, [b])[0]
print("(ii) rho(0) closed = %s, brute steady state = %s" % (mp.nstr(G0[1]/G0[0], 15), mp.nstr(B0[1]/B0[0], 15)))
# (v) R/tau non-separability: (R, tau, k) -> (R c^{1-nu}, c tau, k c^{nu-1}) leaves symbol invariant (kappa = R k fixed)
c = mp.mpf("3.7"); tau0 = mp.mpf(1); nu = mp.mpf("0.8")
f = lambda L, s: Layer(D=L.D, v=L.v, phi=L.phi, R=[r*s for r in L.R], kap=L.kap, y=L.y)
G_a = symbol(0.9, nu, L1, L2, a, [b], tau=tau0)[0]
G_b = symbol(0.9, nu, f(L1, c**(1-nu)), f(L2, c**(1-nu)), a, [b], tau=c*tau0)[0]
print("(v) max rel diff of symbol under (R,tau)->(R c^(1-nu), c tau), kappa fixed: %s" % mp.nstr(max(abs(G_a[i]-G_b[i])/abs(G_a[i]) for i in range(2)), 3))
# (vi) layer-2 law: rho(b') - G2 = (rho(b) - G2) e^{(mu2-mu1)(b'-b)}, G2 = q22/(p22-p12) (layer-2 parameters only)
w = 0.53; bb, bp = 6.0, 11.0
G = symbol(w, nu, L1, L2, a, [bb, bp]); rho = [g[1]/g[0] for g in G]
lam = lam_of(w, nu); p = L2.p(lam); G2 = L2.y[0]*L2.kap[0]/(p[1]-p[0])
lhs = rho[1]-G2; rhs = (rho[0]-G2)*mp.exp((L2.mum(p[1])-L2.mum(p[0]))*(bp-bb))
print("(vi) layer-2 law: |lhs-rhs|/|lhs| = %s" % mp.nstr(abs(lhs-rhs)/abs(lhs), 3))
