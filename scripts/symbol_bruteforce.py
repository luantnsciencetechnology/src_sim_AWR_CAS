# Transfer-symbol lemma: closed formula against a brute-force solve of the first-order system.
from _paths import RESDIR, SCRIPTS, DATA
import mpmath as mp, sys
from mpsymbol import *
mp.mp.dps = 60
# m=3, two layers, D1!=D2, v1!=v2 with phi1 v1 = phi2 v2, phi1!=phi2
L1 = Layer(D=2.0, v=0.8, phi=0.4, R=[2.5, 1.2, 1.7], kap=[0.05, 0.2, 0.01], y=[0.9, 0.7])
L2 = Layer(D=5.0, v=0.8*0.4/0.3, phi=0.3, R=[1.5, 3.0, 1.1], kap=[0.03, 0.1, 0.02], y=[0.9, 0.7])
a = 10.0; xs = [3.0, 10.0, 25.0, 40.0]
worst = 0
for nu in [1.0, 0.7]:
    for w in [0.0, 0.01, 0.3, 2.0, 17.0]:
        G1 = symbol(w, nu, L1, L2, a, xs); G2 = brute(w, nu, L1, L2, a, xs)
        for x, g1, g2 in zip(xs, G1, G2):
            for i in range(3):
                rel = abs(g1[i]-g2[i])/max(abs(g2[i]), mp.mpf(10)**-300)
                worst = max(worst, rel)
print("transfer-symbol lemma: max rel. diff closed formula vs brute force (m=3, two layers, nu in {1,0.7}, 5 freqs, 4 depths):", mp.nstr(worst, 3))
# one-layer reduction: W = exp(-a mu^-(P))  =>  Gamma(b) = exp(b mu^-(P)) e1
L = Layer(D=5, v=5, phi=0.4, R=[2, 1], kap=[0.05, 0.5], y=[1.0])
lam = lam_of(0.67, 1.0)
G = symbol(0.67, 1.0, L, L, 10.0, [58.0])[0]
pp = L.p(lam); Gc = (L.y[0]*L.kap[0])/(pp[1]-pp[0])
closed = Gc*(mp.exp(58*L.mum(pp[0])) - mp.exp(58*L.mum(pp[1])))
print("one-layer Bateman form Gamma2 = G(e^{b mu1}-e^{b mu2}): rel diff", mp.nstr(abs(G[1]-closed)/abs(closed), 3))
# transfer-symbol lemma: confluent case R1=R2, kap1=kap2 (p1=p2 for all w): derivative formula vs limit
Lc = Layer(D=1.0, v=0.5, phi=0.3, R=[1.5, 1.5], kap=[0.1, 0.1], y=[1.0])
lam = lam_of(0.9, 0.8); p = Lc.p(lam)[0]; b = 7.0
dmu = lambda z: -1/mp.sqrt(Lc.v**2 + 4*Lc.D*z)
conf = -Lc.y[0]*Lc.kap[0] * b*dmu(p)*mp.exp(b*Lc.mum(p))
for eps in [1e-4, 1e-8, 1e-12]:
    Le = Layer(D=1.0, v=0.5, phi=0.3, R=[1.5, 1.5], kap=[0.1, 0.1+eps], y=[1.0])
    g = symbol(0.9, 0.8, Le, Le, 3.0, [b])[0][1]
    print("transfer-symbol lemma: eps=%g  |Gamma2(eps)-confluent|/|confluent| =" % eps, mp.nstr(abs(g-conf)/abs(conf), 3))
gb = brute(0.9, 0.8, Lc, Lc, 3.0, [b])[0][1]
print("transfer-symbol lemma: brute force (Jordan block) vs confluent formula rel diff:", mp.nstr(abs(gb-conf)/abs(conf), 3))
# blind-depth lemma(i): Gamma_1 = e^{(b-a)mu2(p12)}/w_1 with w_1 != 0; check |w_1 e^{a mu1(p11)}| = |A_11 + E_11 B_11| stays in a compact of (0,inf)
vals = []
for k in range(-400, 401):
    w = mp.mpf(10)**(k/100); lam = lam_of(w, 0.7)
    p11, p12 = L1.p(lam)[0], L2.p(lam)[0]
    g = symbol(w, 0.7, L1, L2, a, [40.0])[0][0]
    vals.append(abs(mp.exp((40.0-a)*L2.mum(p12) + a*L1.mum(p11))/g))
print("blind-depth lemma(i): |w_1 e^{a mu1^-(p11)}| over w in [1e-4,1e4]: min %s, max %s (A_11 -> (1+eta sqrt(D1 R12/(D2 R11)))/2 = %s)" % (
    mp.nstr(min(vals), 6), mp.nstr(max(vals), 6), mp.nstr((1+(L2.phi*L2.D/(L1.phi*L1.D))*mp.sqrt(L1.D*L2.R[0]/(L2.D*L1.R[0])))/2, 6)))
