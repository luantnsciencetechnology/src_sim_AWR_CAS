import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from chainsideways import chains
from chainsideways.model import ex_twolayer_A
from chainsideways.symbol_mp import Gamma, Gamma_brute
from chainsideways.symbol_np import gamma2
from chainsideways.blind import blind_one_layer


def test_matfun_vs_brute():
    pr = ex_twolayer_A()
    for w in [0.0, 0.3, 2.0]:
        G = Gamma(20, w, pr); Gb = Gamma_brute(20, w, pr)
        assert max(abs(G[i] - Gb[i]) / abs(Gb[i]) for i in range(2)) < 1e-25


def test_numpy_vs_mp():
    pr = chains.nitrification(0.8)
    g1, g2 = gamma2(20.0, np.array([0.1, 1.0]), pr)
    G = Gamma(20.0, 1.0, pr)
    assert abs(complex(G[1]) - g2[1]) / abs(G[1]) < 1e-12


def test_blind_depth_vG():
    r = blind_one_layer(chains.nitrification(1.0))[0]
    assert abs(r["depths"][0] - 15.391) < 1e-3
