"""
Black smile reconstruction from one-coordinate deformations (Experiment 3).

Implements:
  - Direct one-coordinate representation A(b): v(b), k(b) parametric smile
  - ODE reconstruction from an admissible input deformation eta(b)
  - Parametric inversion from b to k using monotone interpolation

Custom implementation — Context7 found no library equivalent
(paper Proposition 5.1).
"""

from __future__ import annotations
from typing import Callable, Tuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator

from src.normal_utils import phi, Phi, R
from src.black_coords import (
    fukasawa_a, fukasawa_b, fukasawa_a_prime, fukasawa_b_prime,
    pricing_cdf_from_formula, pricing_cdf_from_call,
    share_cdf_from_formula, share_cdf_from_put,
    density_deformation_b, density_deformation_a,
    butterfly_factor_v, numerical_deriv,
)


# ---------------------------------------------------------------------------
# Direct one-coordinate representation
# ---------------------------------------------------------------------------

def direct_one_coord(b: np.ndarray, A_fn: Callable, A_prime_fn: Callable) -> dict:
    """
    Direct one-coordinate representation (paper Proposition 5.1):
      v(b) = b - A(b)
      a(b) = A(b)
      k(b) = (b^2 - A(b)^2) / 2 = b*v - v^2/2

    Parameters
    ----------
    b        : b-grid (native coordinate).
    A_fn     : Callable A(b).
    A_prime_fn : Callable A'(b).
    """
    A = A_fn(b)
    A_prime = A_prime_fn(b)

    v = b - A          # total vol in b-coordinate
    a = A              # a = A(b)
    k = (b ** 2 - A ** 2) / 2.0  # = b*v - v^2/2

    # dk/db = b - A*A'  (must be > 0 for invertibility)
    dk_db = b - A * A_prime

    # eta in b-parameterization: eta = (1 - A'(b)) / (b - A(b)*A'(b))
    denom = b - A * A_prime
    with np.errstate(divide='ignore', invalid='ignore'):
        eta_b = np.where(np.abs(denom) > 1e-15, (1.0 - A_prime) / denom, np.nan)

    # Cross-check: compute dv/dk = (dv/db)/(dk/db)
    dv_db = 1.0 - A_prime
    with np.errstate(divide='ignore', invalid='ignore'):
        dv_dk = np.where(np.abs(dk_db) > 1e-15, dv_db / dk_db, np.nan)

    eta_res = float(np.nanmax(np.abs(eta_b - dv_dk)))

    return {
        "b": b, "A": A, "A_prime": A_prime,
        "v": v, "a": a, "k": k,
        "dk_db": dk_db,
        "eta_b": eta_b, "dv_dk": dv_dk,
        "eta_residual": eta_res,
        "min_v": float(np.nanmin(v)),
        "min_dk_db": float(np.nanmin(dk_db)),
        "pass_admissibility": (np.all(v > 0) and np.all(dk_db > 0)),
        "pass_eta_consistency": eta_res < 1e-8,
    }


# ---------------------------------------------------------------------------
# Admissibility checks for eta(b)
# ---------------------------------------------------------------------------

def admissibility_check_eta_b(eta_fn: Callable, b: np.ndarray) -> dict:
    """
    Verify input deformation eta(b) satisfies:
      - Mills bounds: -R(-b) <= eta(b) <= R(b)
      - Non-negative deformation density: M_b = 1 + eta'(b) - b*eta(b) >= 0
    """
    eta_vals = eta_fn(b)
    R_pos = R(b)
    R_neg = R(-b)

    upper_res = eta_vals - R_pos
    lower_res = -R_neg - eta_vals

    eta_prime = numerical_deriv(eta_vals, b, order=4)
    M_b = 1.0 + eta_prime - b * eta_vals

    return {
        "mills_upper_violations": int(np.sum(upper_res > 1e-10)),
        "mills_lower_violations": int(np.sum(lower_res > 1e-10)),
        "M_b_min": float(np.min(M_b)),
        "M_b_violations": int(np.sum(M_b < -1e-10)),
        "pass_mills": (np.all(upper_res <= 1e-10) and np.all(lower_res <= 1e-10)),
        "pass_M_b": np.all(M_b >= -1e-10),
        "_eta": eta_vals,
        "_M_b": M_b,
        "_upper_res": upper_res,
        "_lower_res": lower_res,
    }


# ---------------------------------------------------------------------------
# ODE reconstruction
# ---------------------------------------------------------------------------

def ode_rhs(b_scalar: float, v_scalar: np.ndarray,
            eta_fn: Callable) -> list:
    """
    Right-hand side of the one-coordinate ODE:
        dv/db = eta(b) * v / (1 - (b - v)*eta(b))

    Parameters
    ----------
    b_scalar  : Current b value (scalar from solve_ivp).
    v_scalar  : Current v value (1-element array from solve_ivp).
    eta_fn    : Callable eta(b array).
    """
    b = b_scalar
    v = v_scalar[0]
    eta_val = float(eta_fn(np.array([b]))[0])
    denom = 1.0 - (b - v) * eta_val
    if abs(denom) < 1e-14:
        return [0.0]
    return [eta_val * v / denom]


def reconstruct_smile_ode(eta_fn: Callable, b_grid: np.ndarray,
                           v0: float = 0.2) -> dict:
    """
    Reconstruct a Black smile by integrating the ODE from b=0.

    Parameters
    ----------
    eta_fn : Input deformation eta(b) (callable, vectorized).
    b_grid : Uniform b-grid (must include 0).
    v0     : Initial condition v(0).

    Returns
    -------
    dict with v(b), a(b), k(b), dk/db, and admissibility diagnostics.
    """
    b_min, b_max = b_grid[0], b_grid[-1]

    # Solve forward (b=0 to b_max) and backward (b=0 to b_min)
    b0_idx = np.argmin(np.abs(b_grid))  # index closest to 0
    b0 = float(b_grid[b0_idx])

    sol_fwd = solve_ivp(
        fun=ode_rhs,
        t_span=(b0, b_max),
        y0=[v0],
        t_eval=b_grid[b0_idx:],
        args=(eta_fn,),
        method="RK45",
        rtol=1e-10,
        atol=1e-12,
        dense_output=False,
    )
    sol_bwd = solve_ivp(
        fun=ode_rhs,
        t_span=(b0, b_min),
        y0=[v0],
        t_eval=b_grid[:b0_idx + 1][::-1],
        args=(eta_fn,),
        method="RK45",
        rtol=1e-10,
        atol=1e-12,
        dense_output=False,
    )

    # Assemble full solution
    v_fwd = sol_fwd.y[0]  # on b_grid[b0_idx:]
    v_bwd = sol_bwd.y[0][::-1]  # reversed to match ascending b order

    v_full = np.concatenate([v_bwd[:-1], v_fwd])
    b_full = b_grid

    assert len(v_full) == len(b_full), "ODE solution length mismatch"

    a = b_full - v_full
    k = b_full * v_full - v_full ** 2 / 2.0

    # dk/db = v * (1 - (b - v)*eta)
    eta_vals = eta_fn(b_full)
    dk_db = v_full * (1.0 - (b_full - v_full) * eta_vals)

    return {
        "b": b_full,
        "v": v_full,
        "a": a,
        "k": k,
        "dk_db": dk_db,
        "eta_input": eta_vals,
        "min_v": float(np.min(v_full)),
        "min_dk_db": float(np.min(dk_db)),
        "pass_admissibility": (np.all(v_full > 0) and np.all(dk_db > 0)),
        "ode_success": sol_fwd.success and sol_bwd.success,
    }


def build_common_k_grid(k_parametric: np.ndarray, k_target: np.ndarray,
                         v_parametric: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Interpolate v(k) from the parametric smile onto a common k-grid.

    Uses PchipInterpolator for monotonicity preservation.
    """
    # Ensure k_parametric is strictly monotone
    sort_idx = np.argsort(k_parametric)
    k_sorted = k_parametric[sort_idx]
    v_sorted = v_parametric[sort_idx]

    # Remove duplicate k values
    _, unique_idx = np.unique(k_sorted, return_index=True)
    k_unique = k_sorted[unique_idx]
    v_unique = v_sorted[unique_idx]

    interp = PchipInterpolator(k_unique, v_unique, extrapolate=False)
    k_common = k_target[(k_target >= k_unique[0]) & (k_target <= k_unique[-1])]
    v_common = interp(k_common)

    return k_common, v_common


def verify_reconstructed_eta(recon: dict, eta_fn: Callable,
                              k_target: np.ndarray,
                              interior_frac: float = 0.9) -> dict:
    """
    After ODE reconstruction, interpolate v onto k-grid and verify dv/dk ≈ eta.

    Parameters
    ----------
    recon    : Output of reconstruct_smile_ode.
    eta_fn   : Original input deformation as a function of b.
    k_target : Common k-grid for comparison.
    """
    b_recon = recon["b"]
    k_recon = recon["k"]
    v_recon = recon["v"]

    k_common, v_common = build_common_k_grid(k_recon, k_target, v_recon)
    if len(k_common) < 10:
        return {"pass_eta_recovery": False, "n_points": 0}

    dk = k_common[1] - k_common[0]
    dv_dk = numerical_deriv(v_common, k_common, order=4)

    # Map input eta from b to k: find b(k) via interpolation
    sort_idx = np.argsort(k_recon)
    k_sort = k_recon[sort_idx]
    b_sort = b_recon[sort_idx]
    _, ui = np.unique(k_sort, return_index=True)
    b_interp = PchipInterpolator(k_sort[ui], b_sort[ui], extrapolate=False)
    b_at_k = b_interp(k_common)
    eta_at_k = eta_fn(b_at_k)

    # Compare
    n = len(k_common)
    trim = max(1, int(n * (1 - interior_frac) / 2))
    sl = slice(trim, n - trim)

    residual = float(np.nanmax(np.abs(dv_dk[sl] - eta_at_k[sl])))

    return {
        "k_common": k_common,
        "v_common": v_common,
        "dv_dk": dv_dk,
        "eta_at_k": eta_at_k,
        "eta_recovery_max_res": residual,
        "pass_eta_recovery": residual < 1e-5,
        "n_points": len(k_common),
    }
