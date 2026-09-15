"""
Bachelier local-volatility surface verification (Experiment 4).

Implements:
  - Bachelier surface q(y,t) on a tensor grid
  - Local-variance formula a_loc^2 = 2*(q_t/Lq)*(q - y*q_y)^2/q^4
  - Dupire-type PDE residual verification
  - Calendar monotonicity: dC/dt >= 0 iff q_t <= 0

Custom implementation — Context7 found no library equivalent
(paper Proposition 6.1, Corollary 6.2).
"""

from __future__ import annotations
from typing import Tuple

import numpy as np

from src.normal_utils import phi, Phi
from src.bachelier_utils import (
    bach_c, bach_c_prime, bach_c_double_prime,
    L_operator, numerical_deriv,
)


# ---------------------------------------------------------------------------
# Surface construction
# ---------------------------------------------------------------------------

def build_bachelier_surface_1(y: np.ndarray, t: np.ndarray) -> dict:
    """
    Bachelier benchmark surface:
        q(y, t) = (1 / (0.3 * sqrt(t))) * exp(-y^2 / 4)

    Local variance closed form (not constant in y):
        a_loc^2 = 0.09 * (1+y^2/2)^2 * exp(y^2/2) / (1.5 + y^2/4)
    Equals 0.06 at y=0 and grows with |y|.

    Returns a dict with all surface quantities on the tensor grid
    (axes: y index, t index).
    """
    sig = 0.3
    Y, T = np.meshgrid(y, t, indexing='ij')  # shape (ny, nt)

    # Surface values
    Q = (1.0 / (sig * np.sqrt(T))) * np.exp(-Y ** 2 / 4.0)

    # Analytic partial derivatives w.r.t. y
    Q_y = -(Y / 2.0) * Q
    Q_yy = (-0.5 + Y ** 2 / 4.0) * Q

    # Analytic partial derivative w.r.t. t
    # d/dt [(1/(sig*sqrt(t)))*exp(-y^2/4)] = -1/(2*sig*t^{3/2})*exp(-y^2/4)
    Q_t = -(1.0 / (2.0 * sig * T ** 1.5)) * np.exp(-Y ** 2 / 4.0)

    # Analytic call-price derivatives for PDE verification (paper §6)
    # C(y,t) = c(y)/q(y,t) where c(y)=phi(y)-y*Phi(-y)
    #
    # Using the chain rule result derived in §6 (custom — no library equiv.):
    #   C_t|_K = phi(y) / (2t · q · M_Bach/q)
    #          = phi(y) / (2t · M_Bach/q)   — see derivation in exp4 notes
    # where M_Bach = q - y*q_y = (1+y²/2)*q, so:
    #   C_t|_K = phi(y) / (2t·(1+y²/2)*q) = phi(y)*q/(2t*M_Bach)
    #
    # C_KK via analytic chain-rule factorisation:
    #   C_K  = N/D,  N=-Phi(-y)+(y/2)*c(y),  D=1+y²/2
    #   N'D-ND' = phi(y)*(6+y²)/4
    #   C_KK = (N'D-ND')*q / D³ = phi(y)*(6+y²)*q / (4*(1+y²/2)³)
    from src.normal_utils import phi as _phi
    PHI_Y = _phi(Y)
    # C_t|_K = phi(y) / (2t · q · (1+y²/2))
    # Derivation: C_t|_K = C_t|_y + C_y*(dy/dt)|_K
    #   C_t|_y = c(y)/(2t*q),  (dy/dt)|_K = -y/(2t*(1+y²/2))
    #   C_y = [-Phi(-y)+(y/2)*c(y)]/q
    #   After algebra: C_t|_K = phi(y)/(2t*q*(1+y²/2))
    C_t_K_analytic = PHI_Y / (2.0 * T * Q * (1.0 + Y ** 2 / 2.0))
    # C_KK = phi(y)*(6+y²)*q / (4*(1+y²/2)³)
    # Derivation: C_K = N/D, N'D-ND' = phi(y)*(6+y²)/4, C_KK = (N'D-ND')*q/D³
    C_KK_analytic = PHI_Y * (6.0 + Y ** 2) * Q / (4.0 * (1.0 + Y ** 2 / 2.0) ** 3)

    return {
        "Y": Y, "T": T, "Q": Q,
        "Q_y": Q_y, "Q_yy": Q_yy, "Q_t": Q_t,
        "y": y, "t": t,
        "sigma_ref": sig,
        # Analytic quantities for PDE verification
        "C_t_K_analytic": C_t_K_analytic,
        "C_KK_analytic": C_KK_analytic,
    }


def compute_bachelier_localvol(surf: dict) -> dict:
    """
    Compute Bachelier local variance from the surface dict.

    Formula (paper Proposition 6.1):
        a_loc^2(y, t) = 2 * (q_t / Lq) * (q - y*q_y)^2 / q^4

    Also computes admissibility diagnostics.
    """
    Q = surf["Q"]
    Q_y = surf["Q_y"]
    Q_yy = surf["Q_yy"]
    Q_t = surf["Q_t"]
    Y = surf["Y"]

    # Operator Lq = q_yy + y*q_y - q
    Lq = L_operator(Q, Q_y, Q_yy, Y)

    # Denominator M_Bach = q - y*q_y  (coordinate monotonicity)
    M_Bach = Q - Y * Q_y

    # Local variance
    with np.errstate(divide='ignore', invalid='ignore'):
        a_loc2 = np.where(
            np.abs(Lq) > 1e-15,
            2.0 * (Q_t / Lq) * (M_Bach ** 2) / (Q ** 4),
            np.nan
        )

    return {
        "Lq": Lq,
        "M_Bach": M_Bach,
        "a_loc2": a_loc2,
        "a_loc": np.sqrt(np.maximum(a_loc2, 0.0)),
        "min_Lq": float(np.nanmin(Lq)),
        "min_M_Bach": float(np.nanmin(M_Bach)),
        "min_a_loc2": float(np.nanmin(a_loc2)),
        "max_a_loc2": float(np.nanmax(a_loc2)),
    }


def compute_bachelier_call_prices(surf: dict) -> np.ndarray:
    """
    Build Bachelier call prices C(K(y), t) = s(y, t) * c(y).

    s(y, t) = 1 / q(y, t),  K(y, t) = y * s(y, t),  F=0.
    """
    Q = surf["Q"]
    Y = surf["Y"]
    s = 1.0 / Q
    c_y = bach_c(Y)
    return s * c_y   # shape (ny, nt)


def dupire_pde_residual_bachelier(surf: dict, lv: dict) -> dict:
    """
    Compute Dupire PDE residual: R = C_t|_K - 0.5 * a_loc^2 * C_KK.

    The call price lives on the parametric grid (y, t) where K = y/q(y,t).
    Differentiating at fixed y gives C_t|_y, NOT C_t|_K.  The Jacobian
    correction recovers the PDE-relevant derivative at fixed K:

        (∂y/∂t)|_K = -K_t / K_y = y·q_t / M_Bach

        C_t|_K = C_t|_y + C_y · (∂y/∂t)|_K

    C_KK is computed via the chain rule: C_K = C_y / K_y, then:

        C_KK = (C_yy - C_y · K_yy / K_y) / K_y^2
    """
    Y = surf["Y"]
    Q = surf["Q"]
    Q_t = surf["Q_t"]
    t = surf["t"]

    C_y_grid = compute_bachelier_call_prices(surf)
    ny, nt = C_y_grid.shape

    # --- Use analytic C_t|_K and C_KK when provided by surface builder ---
    # This eliminates finite-difference truncation error from these quantities.
    if "C_t_K_analytic" in surf and "C_KK_analytic" in surf:
        C_t_K = surf["C_t_K_analytic"]
        C_KK = surf["C_KK_analytic"]
    else:
        # Fallback: numerical route with Jacobian correction
        # --- C_t at fixed y ---
        dt = t[1] - t[0]
        C_t_y = np.zeros_like(C_y_grid)
        C_t_y[:, 1:-1] = (C_y_grid[:, 2:] - C_y_grid[:, :-2]) / (2 * dt)
        C_t_y[:, 0] = (C_y_grid[:, 1] - C_y_grid[:, 0]) / dt
        C_t_y[:, -1] = (C_y_grid[:, -1] - C_y_grid[:, -2]) / dt

        # --- C_y for Jacobian correction ---
        C_y_deriv = np.zeros_like(C_y_grid)
        C_yy_grid = np.zeros_like(C_y_grid)
        for j in range(nt):
            C_y_deriv[:, j] = numerical_deriv(C_y_grid[:, j], surf["y"], order=4)
            C_yy_grid[:, j] = numerical_deriv(C_y_deriv[:, j], surf["y"], order=4)

        # Jacobian: (dy/dt)|_K = y·q_t / M_Bach
        M_Bach = lv["M_Bach"]
        with np.errstate(divide='ignore', invalid='ignore'):
            dy_dt_at_K = np.where(np.abs(M_Bach) > 1e-20,
                                   Y * Q_t / M_Bach, 0.0)
        C_t_K = C_t_y + C_y_deriv * dy_dt_at_K

        # C_KK via chain rule
        K_y = M_Bach / Q ** 2
        K_yy = np.zeros_like(K_y)
        for j in range(nt):
            K_yy[:, j] = numerical_deriv(K_y[:, j], surf["y"], order=4)
        with np.errstate(divide='ignore', invalid='ignore'):
            C_KK = np.where(
                np.abs(K_y) > 1e-20,
                (C_yy_grid - C_y_deriv * K_yy / K_y) / K_y ** 2,
                np.nan
            )

    a_loc2 = lv["a_loc2"]
    residual = C_t_K - 0.5 * a_loc2 * C_KK

    return {
        "C_t_K": C_t_K,
        "C_KK": C_KK,
        "residual": residual,
        "max_abs_residual": float(np.nanmax(np.abs(residual))),
        "rms_residual": float(np.nanmean(residual[~np.isnan(residual)] ** 2) ** 0.5),
    }
