"""Regression tests for the key numbers of the paper (pytest; about 30 s)."""
import os, sys, warnings
import numpy as np
import mpmath as mp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
warnings.filterwarnings("ignore")
from chainsideways import chains
from chainsideways.blind import blind_one_layer
from chainsideways.model import ex_twolayer_A
from chainsideways.symbol_np import gamma2
from chainsideways.timedomain import solve_fv_l1, fourier_reference
from chainsideways.paper_quick import robin_zero, G_robin
from chainsideways.analysis import twochannel as bc
from chainsideways.analysis.mpsymbol import Layer, symbol
from chainsideways.analysis.flux_inlet import closed_robin, brute_robin


def _robin_depths(nu, n):
    r = blind_one_layer(chains.nitrification(nu))[0]
    return robin_zero(r["depths"][n - 1], r["omega0"], nu)


def test_blind_depths_flux_inlet_nu1():
    """blind-depth lemma(iii): first three blind depths with the flux inlet, nu = 1 (paper: 15.259, 30.650, 46.040 cm)."""
    for n, ref in ((1, 15.259), (2, 30.650), (3, 46.040)):
        b, w, _, _ = _robin_depths(1.0, n)
        assert abs(b - ref) < 5e-4, (n, b)
        assert abs(G_robin(b, w)[1][0]) < 1e-12 * abs(G_robin(b, w)[0][0])    # a true zero of the daughter channel


def test_blind_depth_flux_inlet_nu08():
    b, _, _, _ = _robin_depths(0.8, 1)
    assert abs(b - 31.419) < 5e-4, b


def test_two_layer_flux_b1():
    """Table tab:blind2, A, flux, n = 1: 34.869 cm; closed form checked against the brute-force two-layer solve."""
    mp.mp.dps = 30
    L1 = Layer(0.25, 0.35 / 0.45, 0.45, [3, 1.2], [0.05, 0.3], [1.0]); L2 = Layer(0.18, 1.0, 0.35, [2, 1], [0.01, 0.1], [1.0])
    g = lambda bb, ww: closed_robin(ww, 1.0, L1, L2, 20.0, [bb])[0][0][1]
    r = mp.findroot(lambda bb, ww: (mp.re(g(bb, ww)), mp.im(g(bb, ww))), (mp.mpf(35.17), mp.mpf(0.357)), tol=1e-20, maxsteps=60)
    assert abs(float(r[0]) - 34.869) < 5e-4, r
    mp.mp.dps = 60
    gb = brute_robin(r[1], 1.0, L1, L2, 20.0, [r[0], 0.97 * r[0]])
    assert abs(gb[0][1]) / abs(gb[1][1]) < 1e-15


def test_certified_bracket_b1():
    """Certified two-channel error at b1 (flux inlet, MA, delta = 1e-9): paper [0.31447, 0.31450]."""
    bR, wR, _, _ = _robin_depths(1.0, 1)
    pl = np.logspace(-13, -2, 400)
    w = np.unique(np.concatenate([bc.wgrid(), wR * (1 + np.linspace(-0.05, 0.05, 2001)), wR * (1 + np.linspace(-1e-3, 1e-3, 801)),
                                  wR * (1 + np.concatenate([-pl, [0.0], pl]))]))
    g1, g2 = G_robin(bR, w); pw = bc.prior(w, 1.0, 1.0); d = 1e-9
    up, lo, l1, l2, _ = bc.two_channel(g1, g2, np.ones_like(w), pw, 1.0, d, d)
    up = max(up, bc.refine_check(lambda bb, ww: G_robin(bb, ww), bR, np.ones_like, w, 1.0, 1.0, 1.0, d, d, l1, l2))
    assert lo <= up
    assert 0.314465 <= lo and up <= 0.314505, (lo, up)          # rounds to [0.31447, 0.31450]
    assert (up - lo) / up < 1.5e-4


def test_atoms_lower_bound_is_exact_lp_optimum():
    """The LP-free lower bound (basic-solution enumeration) equals the LP optimum on random small instances.
    scipy's HiGHS is used here only as an independent cross-check."""
    from scipy.optimize import linprog
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = 12; c = rng.uniform(0, 1, n); A = np.vstack([np.ones(n), rng.uniform(0, 5, (2, n))])
        v = bc.atoms_lp_max(c, A)
        r = linprog(-c, A_ub=A, b_ub=np.ones(3), bounds=(0, None), method="highs")
        assert abs(v + r.fun) < 1e-9 * max(1, abs(r.fun))


def test_lemma1_time_domain_order():
    """FV + L1 Caputo scheme vs Fourier inversion (nu = 0.8, two layers): paper errors 5.9e-3 and 2.4e-3 at h = 0.2, 0.1,
    observed order about 1.3."""
    pr = ex_twolayer_A(); T0 = 10.0
    f = lambda t: np.where((t > 0) & (t < T0), np.sin(np.pi * t / T0) ** 2, 0.0)
    b, T = 20.0, 150.0
    tr, cr = fourier_reference(pr, f, b, T, 0.01, lambda bb, om: gamma2(bb, om, pr), pad=64)
    err = []
    for h in (0.2, 0.1):
        t, C = solve_fv_l1(pr, f, X=80.0, h=h, T=T, dt=h, probes=[b]); step = int(round(h / 0.01))
        err.append(float(np.max(np.abs(C[0][0] - cr[0][::step])) / np.max(np.abs(cr[0]))))
    assert abs(err[0] - 5.9e-3) < 5e-5 and abs(err[1] - 2.4e-3) < 5e-5, err
    order = np.log2(err[0] / err[1])
    assert 1.1 < order < 1.6, order
