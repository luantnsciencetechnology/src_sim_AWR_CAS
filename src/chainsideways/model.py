"""Model parameters for the two-layer m-species sequential decay chain (time-fractional, Caputo order nu).

Layer j (j = 0: 0 < x < a, j = 1: x > a, semi-infinite), species i = 0..m-1:
    R[j][i] tau^(nu-1) d_t^nu c_i = D[j] c_i'' - v[j] c_i' - kap[j][i] c_i + y[i-1] kap[j][i-1] c_{i-1}
kap = R*k (decay in both phases, van Genuchten 1985 Eq. 5 convention).
Interface x=a: c continuous, phi[0] D[0] c'(a-) = phi[1] D[1] c'(a+)   (phi[0] v[0] = phi[1] v[1]).
Inlet: c_0(0,t) = f(t) (unknown), c_i(0,t) = 0 for i >= 1.  Zero initial data.
Fourier convention: c_hat(omega) = int c(t) exp(-i omega t) dt, so d_t^nu -> (i omega)^nu.
"""
from dataclasses import dataclass, field, replace
from typing import List
import numpy as np


@dataclass
class Params:
    a: float                      # thickness of layer 1 (top layer)
    D: List[float]                # dispersion coefficient per layer
    v: List[float]                # pore-water velocity per layer
    phi: List[float]              # porosity per layer (phi[0] v[0] = phi[1] v[1])
    R: List[List[float]]          # R[j][i] retardation of species i in layer j
    kap: List[List[float]]        # kap[j][i] = R k (identifiable decay coefficient)
    y: List[float]                # y[i] yield i -> i+1 (len m-1)
    nu: float = 1.0
    tau: float = 1.0              # time scale making k a 1/T rate (R and tau not separable)
    name: str = ""

    @property
    def m(self):
        return len(self.R[0])

    @property
    def K(self):
        """flux ratio phi2 D2 / (phi1 D1)."""
        return self.phi[1] * self.D[1] / (self.phi[0] * self.D[0])

    def check(self):
        assert abs(self.phi[0] * self.v[0] - self.phi[1] * self.v[1]) < 1e-12 * max(1, self.phi[0] * self.v[0]), \
            "water balance phi1 v1 = phi2 v2 violated"
        assert len(self.y) == self.m - 1
        return self

    def q(self, j):
        """production coefficients q[i] = y[i-1] kap[j][i-1] (i>=1), q[0] = 0."""
        return [0.0] + [self.y[i - 1] * self.kap[j][i - 1] for i in range(1, self.m)]

    def one_layer(self):
        """homogeneous column with the layer-2 (= layer-1) parameters: a -> 0 equivalent."""
        return replace(self, a=0.0)

    def scaled(self, **kw):
        return replace(self, **kw)


def s_of_omega(omega, nu, tau=1.0):
    """s(omega) = tau^(nu-1) (i omega)^nu, principal branch; works for numpy arrays and scalars."""
    omega = np.asarray(omega, dtype=float)
    return tau ** (nu - 1) * (1j * omega) ** nu


def kappa_hf(omega, nu, tau=1.0):
    """Re sqrt(s(omega)) = tau^((nu-1)/2) |omega|^(nu/2) cos(nu pi/4)."""
    return tau ** ((nu - 1) / 2) * np.abs(omega) ** (nu / 2) * np.cos(nu * np.pi / 4)


# ---------------------------------------------------------------- parameter sets
def ex_twolayer_A():
    """Illustrative two-layer set (units cm, day); the daughter is more mobile."""
    return Params(a=10.0, D=[2.0, 5.0], v=[1.0, 0.8], phi=[0.4, 0.5],
                  R=[[3.0, 1.5], [2.0, 1.2]],
                  kap=[[3.0 * 0.02, 1.5 * 0.01], [2.0 * 0.01, 1.2 * 0.005]],
                  y=[1.0], nu=0.8, name="twolayer_A")


def ex_vg_cho(nu=1.0):
    """van Genuchten (1985) Comput. Geosci. 11:129-147, Example 1 (nitrification, Cho 1971), Eq. (42):
    v = 1 cm/h, D = 0.18 cm^2/h, R1 = 2, R2 = 1, mu1 R1 = 0.01 /h, mu2 = 0.1 /h (R2 = 1 so kap2 = 0.1 /h).
    Units cm, hour. Homogeneous column (both 'layers' identical). Species NH4+ -> NO2-."""
    R = [2.0, 1.0]
    kap = [0.01, 0.1]
    return Params(a=0.0, D=[0.18, 0.18], v=[1.0, 1.0], phi=[1.0, 1.0], R=[R, R], kap=[kap, kap],
                  y=[1.0], nu=nu, tau=1.0, name=f"vanGenuchten1985_Cho_nu{nu}")
