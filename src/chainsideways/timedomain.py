"""Independent time-domain reference solver (E1): cell-centred-at-nodes finite volumes in x
(conservative fluxes phi_j D_j c_x and phi v c, interface at a node, porosity-weighted capacities),
L1 scheme for the Caputo derivative (order 2 - nu in time; backward Euler for nu = 1),
species solved sequentially (lower-triangular coupling), Dirichlet inlet, zero-gradient far end.
"""
import numpy as np
from math import gamma as Gfun
from scipy.linalg import solve_banded
from .model import Params


def solve_fv_l1(pr: Params, f, X, h, T, dt, probes):
    """returns t (nt+1), C[i][probe_index, :]  concentrations at probe depths (nodes nearest)."""
    m = pr.m
    N = int(round(X / h))
    x = np.linspace(0, X, N + 1)
    ia = int(round(pr.a / h))
    assert abs(x[ia] - pr.a) < 1e-9 * max(1, pr.a) or pr.a == 0
    lay = (x > pr.a + 1e-12).astype(int)          # node layer (interface node handled by halves)
    Fw = pr.phi[0] * pr.v[0]
    nt = int(round(T / dt))
    t = np.arange(nt + 1) * dt
    nu, tau = pr.nu, pr.tau
    coef = tau ** (nu - 1) * dt ** (-nu) / Gfun(2 - nu)
    bl = np.arange(1, nt + 2) ** (1 - nu) - np.arange(0, nt + 1) ** (1 - nu)    # b_l, l=0..nt
    # face properties: face k+1/2 between nodes k, k+1 lies in layer of midpoint
    xm = 0.5 * (x[:-1] + x[1:])
    jf = (xm > pr.a).astype(int)
    Gd = np.array([pr.phi[j] * pr.D[j] for j in jf]) / h          # diffusive conductance per face
    # half-cell weights for capacities/reactions at node k: left half in layer of face k-1/2, right half face k+1/2
    def nodal(weight):   # weight(j) -> per unit volume quantity; returns nodal integrated value (unknown nodes 1..N)
        w = np.zeros(N + 1)
        w[1:] += 0.5 * h * np.array([weight(j) for j in jf])      # left half of node k = face k-1/2 (k>=1)
        w[:-1] += 0.5 * h * np.array([weight(j) for j in jf])     # right half of node k = face k+1/2
        return w[1:]
    pidx = [int(round(p / h)) for p in probes]
    out = [np.zeros((len(probes), nt + 1)) for _ in range(m)]
    Cprev = [None] * m
    fvals = f(t)
    for i in range(m):
        cap = nodal(lambda j: pr.phi[j] * pr.R[j][i])
        rea = nodal(lambda j: pr.phi[j] * pr.kap[j][i])
        prod = nodal(lambda j: pr.phi[j] * (pr.y[i - 1] * pr.kap[j][i - 1] if i > 0 else 0.0))
        n = N   # unknowns nodes 1..N
        # operator A c (unknown vector u = c[1..N]):  sum of fluxes into node
        main = np.zeros(n); lower = np.zeros(n); upper = np.zeros(n)
        for k in range(1, N + 1):
            r = k - 1
            gl = Gd[k - 1]
            main[r] -= gl; lower[r] += gl                 # coupling to k-1
            # advective flux at face k-1/2: Fw (c_{k-1}+c_k)/2 enters
            lower[r] += 0.5 * Fw; main[r] += 0.5 * Fw
            if k < N:
                gr = Gd[k]
                main[r] -= gr; upper[r] += gr
                upper[r] -= 0.5 * Fw; main[r] -= 0.5 * Fw
            else:
                main[r] -= Fw          # outflow face: advective flux Fw c_N, zero diffusive gradient
        main -= rea
        diag_t = coef * cap
        ab = np.zeros((3, n))
        ab[0, 1:] = -upper[:-1]
        ab[1, :] = diag_t - main
        ab[2, :-1] = -lower[1:]
        hist = np.zeros((nt + 1, n))   # increments c^l - c^{l-1}
        u = np.zeros(n)
        U = np.zeros((nt + 1, n))
        for s in range(1, nt + 1):
            # history: sum_{l=1}^{s-1} b_l (c^{s-l} - c^{s-l-1})
            if s > 1:
                H = bl[1:s][::-1] @ hist[1:s]
            else:
                H = 0.0
            rhs = diag_t * (u - H)
            bc = fvals[s] if i == 0 else 0.0
            rhs[0] += (Gd[0] + 0.5 * Fw) * bc
            if i > 0:
                rhs += prod * Cprev[i - 1][s]
            unew = solve_banded((1, 1), ab, rhs)
            hist[s] = unew - u
            u = unew
            U[s] = u
        Cprev[i] = U
        for pk, pi_ in enumerate(pidx):
            out[i][pk] = U[:, pi_ - 1]
    return t, out


def fourier_reference(pr: Params, f, b, T, dt, gamma_fun, pad=64):
    """c(b,t) on [0,T] by FFT with period pad*T: c = ifft(Gamma(omega) fft(f))."""
    Np = int(round(pad * T / dt))
    Np = 1 << int(np.ceil(np.log2(Np)))
    t = np.arange(Np) * dt
    fv = f(t)
    om = 2 * np.pi * np.fft.fftfreq(Np, d=dt)
    G = gamma_fun(b, om)
    out = []
    Fh = np.fft.fft(fv)
    for Gi in G:
        out.append(np.real(np.fft.ifft(Gi * Fh)))
    nT = int(round(T / dt))
    return t[:nT + 1], [o[:nT + 1] for o in out]
