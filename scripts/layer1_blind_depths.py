# Blind depths created by layer 1 when layer 2 violates the sign condition (family a = 5..25 cm).
from _paths import RESDIR, SCRIPTS, DATA
import mpmath as mp, sys
from mpsymbol import *
s2 = open(SCRIPTS + 'blind_depths.py').read()
exec(s2.split('print("=== blind-depth lemma(ii)')[0])
L1 = L2 = Layer(D=0.18, v=1.0, phi=1.0, R=[2, 1], kap=[0.01, 0.1], y=[1.0]); a = 10.0
exec('def two_layer_parts' + s2.split('def two_layer_parts')[1].split('for nu in [1.0, 0.8]:')[0])
A1 = Layer(D=0.18, v=1.0, phi=1.0, R=[2, 1], kap=[0.01, 0.1], y=[1.0])
A2 = Layer(D=0.18, v=1.0, phi=1.0, R=[2, 1], kap=[0.1, 0.01], y=[1.0])
for aa in [float(x) for x in (sys.argv[1:] or ["5", "10", "15", "20", "25"])]:
    mp.mp.dps = 50 if aa < 22 else 120
    res = sorted(blind_two(1.0, nmax=4, L1=A1, L2=A2, a=aa, wlo=-3, whi=1.5, N=600), key=lambda t: t[2])
    print("a=%4.1f: blind depths (n, w, b, |G2(b)|/|G2(b-0.5)|):" % aa, [(n, mp.nstr(w, 6), mp.nstr(b, 7), mp.nstr(r, 2)) for (n, w, b, r, _) in res])
