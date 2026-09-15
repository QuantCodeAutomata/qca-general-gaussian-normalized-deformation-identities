"""
Black local-volatility surface verification (Experiment 4).

Implements:
  - Black benchmark surface v(k,t) = 0.2*sqrt(t)
  - Local-variance formula sigma_loc^2 = 2*v_t / (v_kk + v*a_k*b_k)
  - Three equivalent formula routes
  - Dupire PDE residual verification (normalized Black call)
  - Slice-by-slice reconstructed surface from eta(b) = 0.1*exp(-b^2/2)

Custom implementation — Context7 found no library equivalent
(paper Proposition 6.3, Corollary 6.4).
"""

from __future__ import annotations
from typing import Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator

from src.normal_utils import phi, Phi
from src.black_coords import (
    fukasawa_a, fukasawa_b, fukasawa_a_prime, fukasawa_b_prime,
    black_call, black_put,
    pricing_cdf_from_formula, pricing_cdf_from_call,
    density_deformation_b, density_deformation_a,
    butterfly_factor_v, numerical_deriv,
)
from src.reconstruction import reconstruct_smile_ode, build_common_k_grid


# ---------------------------------------------------------------------------
# Benchmark surface
# ---------------------------------------------------------------------------

def build_black_surface_benchmark(k: np.ndarray, t: np.ndarray,
                                   v0: float = 0.2) -> dict:
    """
    Black benchmark surface: v(k, t) = v0 * sqrt(t).

    Expected: sigma_loc = v0 = 0.2 everywhere.

    Returns a dict with all required surface quantities on the tensor grid
    (axes: k index, t index).
    """
    K_grid, T_grid = np.meshgrid(k, t, indexing='ij')  # (nk, nt)

    V = v0 * np.sqrt(T_grid)
    V_k = np.zeros_like(V)
    V_kk = np.zeros_like(V)
    V_t = v0 / (2.0 * np.sqrt(T_grid))

    return {
        "k": k, "t": t, "K_grid": K_grid, "T_grid": T_grid,
        "V": V, "V_k": V_k, "V_kk": V_kk, "V_t": V_t,
        "v0": v0, "name": "benchmark",
    }


def compute_black_localvol(surf: dict) -> dict:
    """
    Compute Black local variance from three equivalent routes:

    Route 1: sigma_loc^2 = 2*v_t / (v_kk + v*a_k*b_k)
    Route 2: sigma_loc^2 = 2*v_t / (b_k * m_b)
    Route 3: sigma_loc^2 = 2*v_t / (a_k * m_a)

    Parameters
    ----------
    surf : Output of build_black_surface_benchmark or reconstructed surface dict.
    """
    V = surf["V"]
    V_k = surf["V_k"]
    V_kk = surf["V_kk"]
    V_t = surf["V_t"]
    K_grid = surf["K_grid"]
    T_grid = surf["T_grid"]

    # Compute Fukasawa coordinates and their derivatives
    a = fukasawa_a(K_grid, V)
    b = fukasawa_b(K_grid, V)
    a_k = fukasawa_a_prime(K_grid, V, V_k)
    b_k = fukasawa_b_prime(K_grid, V, V_k)

    # Route 1
    denom1 = V_kk + V * a_k * b_k
    with np.errstate(divide='ignore', invalid='ignore'):
        sigma_loc2_r1 = np.where(np.abs(denom1) > 1e-15, 2.0 * V_t / denom1, np.nan)

    # Route 2: m_b
    # d(eta)/db = d(v_k)/dk / b_k = v_kk / b_k
    with np.errstate(divide='ignore', invalid='ignore'):
        eta_prime_b = np.where(np.abs(b_k) > 1e-15, V_kk / b_k, np.nan)
    m_b = density_deformation_b(V_k, eta_prime_b, b)
    denom2 = b_k * m_b
    with np.errstate(divide='ignore', invalid='ignore'):
        sigma_loc2_r2 = np.where(np.abs(denom2) > 1e-15, 2.0 * V_t / denom2, np.nan)

    # Route 3: m_a
    with np.errstate(divide='ignore', invalid='ignore'):
        eta_prime_a = np.where(np.abs(a_k) > 1e-15, V_kk / a_k, np.nan)
    m_a = density_deformation_a(V_k, eta_prime_a, a)
    denom3 = a_k * m_a
    with np.errstate(divide='ignore', invalid='ignore'):
        sigma_loc2_r3 = np.where(np.abs(denom3) > 1e-15, 2.0 * V_t / denom3, np.nan)

    # Cross-comparison
    res_12 = float(np.nanmax(np.abs(sigma_loc2_r1 - sigma_loc2_r2)))
    res_13 = float(np.nanmax(np.abs(sigma_loc2_r1 - sigma_loc2_r3)))

    return {
        "a": a, "b": b, "a_k": a_k, "b_k": b_k,
        "m_b": m_b, "m_a": m_a,
        "denom1": denom1, "denom2": denom2, "denom3": denom3,
        "sigma_loc2_r1": sigma_loc2_r1,
        "sigma_loc2_r2": sigma_loc2_r2,
        "sigma_loc2_r3": sigma_loc2_r3,
        "residual_r1_r2": res_12,
        "residual_r1_r3": res_13,
        "min_denom1": float(np.nanmin(denom1)),
        "min_denom2": float(np.nanmin(denom2)),
        "min_denom3": float(np.nanmin(denom3)),
        "sigma_loc_mean": float(np.nanmean(np.sqrt(np.maximum(sigma_loc2_r1, 0)))),
        "pass_three_routes_agree": (res_12 < 1e-8 and res_13 < 1e-8),
    }


def dupire_pde_residual_black(surf: dict, lv: dict) -> dict:
    """
    Normalized Black Dupire PDE residual:
        c_t - 0.5 * sigma_loc^2 * (c_kk - c_k) = 0

    where c(k, t) = Phi(-a) - exp(k)*Phi(-b) is the normalized Black call.

    Returns residuals and summary statistics.
    """
    V = surf["V"]
    V_k = surf["V_k"]
    K_grid = surf["K_grid"]
    k = surf["k"]
    t = surf["t"]
    sigma_loc2 = lv["sigma_loc2_r1"]

    # Normalized call prices
    C = black_call(K_grid, V)

    # c_t via finite differences in t
    dt = t[1] - t[0]
    C_t = np.zeros_like(C)
    C_t[:, 1:-1] = (C[:, 2:] - C[:, :-2]) / (2 * dt)
    C_t[:, 0] = (C[:, 1] - C[:, 0]) / dt
    C_t[:, -1] = (C[:, -1] - C[:, -2]) / dt

    # c_k and c_kk slice-by-slice
    nk, nt = C.shape
    C_k = np.zeros_like(C)
    C_kk = np.zeros_like(C)
    for j in range(nt):
        C_k[:, j] = numerical_deriv(C[:, j], k, order=4)
        C_kk[:, j] = numerical_deriv(C_k[:, j], k, order=4)

    # PDE residual: R = c_t - 0.5*sigma_loc^2*(c_kk - c_k)
    residual = C_t - 0.5 * sigma_loc2 * (C_kk - C_k)

    return {
        "C": C, "C_t": C_t, "C_k": C_k, "C_kk": C_kk,
        "residual": residual,
        "max_abs_residual": float(np.nanmax(np.abs(residual))),
        "rms_residual": float(np.sqrt(np.nanmean(residual ** 2))),
    }


# ---------------------------------------------------------------------------
# Reconstructed Black surface (slice-by-slice ODE)
# ---------------------------------------------------------------------------

def build_reconstructed_black_surface(b: np.ndarray, t: np.ndarray,
                                       k_common: np.ndarray) -> dict:
    """
    Build a Black surface slice-by-slice using the one-coordinate ODE.

    eta(b) = 0.1 * exp(-b^2/2), seed v(0, t_j) = 0.2*sqrt(t_j).

    Parameters
    ----------
    b        : b-grid in [-4, 4].
    t        : Maturity grid.
    k_common : Common k-grid for interpolation across maturities.
    """
    eta_fn = lambda b_arr: 0.1 * np.exp(-b_arr ** 2 / 2.0)

    slices = []
    for t_j in t:
        v0_j = 0.2 * np.sqrt(t_j)
        recon = reconstruct_smile_ode(eta_fn, b, v0=v0_j)
        slices.append(recon)

    # Interpolate each maturity slice onto the common k-grid
    V_common = np.zeros((len(k_common), len(t)))
    for j, recon in enumerate(slices):
        k_j = recon["k"]
        v_j = recon["v"]
        sort_idx = np.argsort(k_j)
        k_sort = k_j[sort_idx]
        v_sort = v_j[sort_idx]
        _, ui = np.unique(k_sort, return_index=True)
        interp = PchipInterpolator(k_sort[ui], v_sort[ui], extrapolate=False)
        v_interp = interp(k_common)
        V_common[:, j] = v_interp

    K_grid, T_grid = np.meshgrid(k_common, t, indexing='ij')

    # Compute v_k, v_kk slice-by-slice
    V_k = np.zeros_like(V_common)
    V_kk = np.zeros_like(V_common)
    for j in range(len(t)):
        mask = ~np.isnan(V_common[:, j])
        if np.sum(mask) > 10:
            V_k[mask, j] = numerical_deriv(V_common[mask, j], k_common[mask], order=4)
            V_kk[mask, j] = numerical_deriv(V_k[mask, j], k_common[mask], order=4)

    # v_t via finite differences in t
    dt = t[1] - t[0]
    V_t = np.zeros_like(V_common)
    V_t[:, 1:-1] = (V_common[:, 2:] - V_common[:, :-2]) / (2 * dt)
    V_t[:, 0] = (V_common[:, 1] - V_common[:, 0]) / dt
    V_t[:, -1] = (V_common[:, -1] - V_common[:, -2]) / dt

    return {
        "k": k_common, "t": t, "K_grid": K_grid, "T_grid": T_grid,
        "V": V_common, "V_k": V_k, "V_kk": V_kk, "V_t": V_t,
        "slices": slices, "name": "reconstructed",
    }
