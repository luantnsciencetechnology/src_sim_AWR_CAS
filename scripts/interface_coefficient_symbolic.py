# Fastest-path theorem, m = 2: closed form of the interface mode-conversion coefficient tau_21 (sympy) (symbolic)
from _paths import RESDIR, SCRIPTS, DATA
import sympy as sp
a1, b1, a2, b2 = sp.symbols('a1 b1 a2 b2', positive=True)   # a_j = sqrt(R_{1j}), b_j = sqrt(R_{2j})
q1, q2, g = sp.symbols('q1 q2 g', nonzero=True)              # q_j = y kappa_{1j};  g = eta*sqrt(D1/D2) > 0
def sqrtN(a, b, q, pw):   # (lower bidiagonal [[a^2,0],[-q,b^2]])^(pw), pw=+-1/2, via divided difference
    f = lambda z: z**pw
    dd = (f(b**2) - f(a**2))/(b**2 - a**2)
    return sp.Matrix([[f(a**2), 0], [-q*dd, f(b**2)]])
N1 = sp.Matrix([[a1**2, 0], [-q1, b1**2]]); N2 = sp.Matrix([[a2**2, 0], [-q2, b2**2]])
Ap = sp.Rational(1, 2)*(sp.eye(2) + g*sqrtN(a1, b1, q1, sp.Rational(-1, 2))*sqrtN(a2, b2, q2, sp.Rational(1, 2)))
Ai = sp.simplify(Ap.inv())
# right eigenvector of N1 for R11 (normalised (v)_1=1); left eigenvector of N2 for R22 (normalised (w)_2=1)
v1 = sp.Matrix([1, -q1/(a1**2 - b1**2)])
w2 = sp.Matrix([[-q2/(b2**2 - a2**2), 1]])
assert sp.simplify(N1*v1 - a1**2*v1) == sp.zeros(2, 1) and sp.simplify(w2*N2 - b2**2*w2) == sp.zeros(1, 2)
tau21 = sp.factor(sp.simplify((w2*Ai*v1)[0]))
print("tau_21 =", tau21)
num, den = sp.fraction(tau21)
print("numerator factored:", sp.factor(num))
# check: identical layers (a1=a2, b1=b2, q1=q2, g=1) => tau_21 = 0 (no conversion without interface)
print("identical layers ->", sp.simplify(tau21.subs({a2: a1, b2: b1, q2: q1, g: 1})))
print("q1 = q2 = q, R_{s1}=R_{s2} (only D, phi jump) ->", sp.factor(sp.simplify(tau21.subs({a2: a1, b2: b1, q2: q1}))))
