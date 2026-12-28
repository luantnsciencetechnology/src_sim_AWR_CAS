# B_inf = E sup_w |Gamma(theta)/Gamma(theta~) - 1| / sqrt(1+w^2) for the kappa perturbations (log-domain, no underflow)
from _paths import RESDIR, SCRIPTS, DATA
import numpy as np, mpmath as mp, sys
from mpsymbol import *
mp.mp.dps = 30; nu, b = 0.8, 20.0
ws = np.concatenate([[0.0], np.logspace(-5, 4, 1500)])
def lG(L): return [mp.log(symbol(w, nu, L, L, 1.0, [b])[0][0]) for w in ws]
t = lG(Layer(D=0.18, v=1.0, phi=1.0, R=[2, 1], kap=[0.01, 0.1], y=[1.0]))
for lab, k1 in [("kap+30%", 0.013), ("kap-30%", 0.007)]:
    m = lG(Layer(D=0.18, v=1.0, phi=1.0, R=[2, 1], kap=[k1, 0.1], y=[1.0]))
    B = max(float(abs(mp.exp(a - c) - 1))/np.sqrt(1+w**2) for a, c, w in zip(t, m, ws))
    print(lab, "B_inf = %.4f ; bound E(e^{Da|eps|}-1) = %.4f" % (B, np.expm1(0.2*0.3)))
