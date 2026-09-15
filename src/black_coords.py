"""
Black fixed-maturity implied-volatility coordinate framework (Experiment 3).

Implements Fukasawa coordinates a(k), b(k), normalized Black call/put prices,
pricing-measure and share-measure CDF recovery, and the density-deformation
butterfly identity.

Custom implementation — Context7 found no library equivalent
(paper Proposition 4.1, Theorem 4.2, Proposition 5.1).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Tuple

import numpy as np
from scipy.stats import norm

from src.normal_utils import phi, Phi


# ---------------------------------------------------------------------------
# Fukasawa coordinates
# ---------------------------------------------------------------------------

def fukasawa_a(k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Fukasawa d2 coordinate: a(k) = k/v(k) - v(k)/2.

    k: log-forward moneyness.  v: total implied volatility sqrt(sigma^2 * T).
    """
    return k / v - v / 2.0


def fukasawa_b(k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Fukasawa d1 coordinate: b(k) = k/v(k) + v(k)/2.
    """
    return k / v + v / 2.0


def fukasawa_a_prime(k: np.ndarray, v: np.ndarray, v_k: np.ndarray) -> np.ndarray:
    """
    Derivative a'(k) = (1 - b(k)*eta(k)) / v(k), where eta = v'(k).

    Derivation:
        a = k/v - v/2
        a' = (v - k*v')/v^2 - v'/2 = (1 - eta*k/v)/v - eta/2
           = (1/v)(1 - eta*(k/v + v/2)) = (1 - b*eta)/v
    """
    b = fukasawa_b(k, v)
    return (1.0 - b * v_k) / v


def fukasawa_b_prime(k: np.ndarray, v: np.ndarray, v_k: np.ndarray) -> np.ndarray:
    """
    Derivative b'(k) = (1 - a(k)*eta(k)) / v(k).
    """
    a = fukasawa_a(k, v)
    return (1.0 - a * v_k) / v


# ---------------------------------------------------------------------------
# Normalized Black prices
# ---------------------------------------------------------------------------

def black_call(k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Forward-normalized Black call: c(k) = Phi(-a(k)) - exp(k)*Phi(-b(k)).

    Represents C(K)/(F * P), where F is the forward and P the discount.
    Pricing convention: F=1, K=exp(k).
    """
    a = fukasawa_a(k, v)
    b = fukasawa_b(k, v)
    return Phi(-a) - np.exp(k) * Phi(-b)


def black_put(k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Forward-normalized Black put: p(k) = exp(k)*Phi(b(k)) - Phi(a(k)).

    By put-call parity: p = exp(k) - 1 + c.
    """
    a = fukasawa_a(k, v)
    b = fukasawa_b(k, v)
    return np.exp(k) * Phi(b) - Phi(a)


# ---------------------------------------------------------------------------
# CDF recovery
# ---------------------------------------------------------------------------

def pricing_cdf_from_formula(k: np.ndarray, v: np.ndarray,
                              v_k: np.ndarray) -> np.ndarray:
    """
    Pricing-measure CDF from deformation formula (paper Proposition 4.1):
        h_Q(k) = Phi(b(k)) + phi(b(k)) * eta(k)
    where eta(k) = v'(k).
    """
    b = fukasawa_b(k, v)
    return Phi(b) + phi(b) * v_k


def pricing_cdf_from_call(k: np.ndarray, v: np.ndarray,
                           v_k: np.ndarray) -> np.ndarray:
    """
    Pricing-measure CDF from call-price derivative (independent route):
        h_Q(k) = 1 + exp(-k) * c'(k)

    c'(k) is computed analytically from the Black formula.
    """
    a = fukasawa_a(k, v)
    b = fukasawa_b(k, v)
    a_k = fukasawa_a_prime(k, v, v_k)
    b_k = fukasawa_b_prime(k, v, v_k)

    # c(k) = Phi(-a) - exp(k)*Phi(-b)
    # c'(k) = -phi(-a)*a' + phi(-b)*(b'*exp(k)) - exp(k)*Phi(-b)
    # Note: -phi(-a)*a' = -phi(a)*a' and phi(-b) = phi(b)
    c_prime = -phi(a) * a_k + np.exp(k) * (phi(b) * b_k - Phi(-b))

    return 1.0 + np.exp(-k) * c_prime


def share_cdf_from_formula(k: np.ndarray, v: np.ndarray,
                            v_k: np.ndarray) -> np.ndarray:
    """
    Share-measure CDF from deformation formula:
        h_S(k) = Phi(a(k)) + phi(a(k)) * eta(k)
    """
    a = fukasawa_a(k, v)
    return Phi(a) + phi(a) * v_k


def share_cdf_from_put(k: np.ndarray, v: np.ndarray, v_k: np.ndarray) -> np.ndarray:
    """
    Share-measure CDF from h_Q and put:
        h_S(k) = exp(k) * h_Q(k) - p(k)

    where h_Q is recovered from the call derivative.
    """
    h_Q = pricing_cdf_from_call(k, v, v_k)
    p = black_put(k, v)
    return np.exp(k) * h_Q - p


# ---------------------------------------------------------------------------
# Density identity
# ---------------------------------------------------------------------------

def density_deformation_b(eta_vals: np.ndarray, eta_prime_b: np.ndarray,
                            b: np.ndarray) -> np.ndarray:
    """
    Density deformation in b-coordinate: m_b(b) = 1 + d(eta)/d(b) - b*eta."""
    return 1.0 + eta_prime_b - b * eta_vals


def density_deformation_a(eta_vals: np.ndarray, eta_prime_a: np.ndarray,
                            a: np.ndarray) -> np.ndarray:
    """
    Density deformation in a-coordinate: m_a(a) = 1 + d(eta)/d(a) - a*eta."""
    return 1.0 + eta_prime_a - a * eta_vals


def butterfly_factor_v(v: np.ndarray, v_k: np.ndarray, v_kk: np.ndarray,
                       a_k: np.ndarray, b_k: np.ndarray) -> np.ndarray:
    """
    Butterfly factor (paper Theorem 4.2):
        BF = v''(k) + v(k)*a'(k)*b'(k)

    BF >= 0 is the no-arbitrage condition.
    """
    return v_kk + v * a_k * b_k


def numerical_deriv(f: np.ndarray, x: np.ndarray, order: int = 4) -> np.ndarray:
    """4th-order central finite difference."""
    dx = x[1] - x[0]
    n = len(f)
    d = np.zeros(n)
    if order == 4 and n > 4:
        d[2:-2] = (-f[4:] + 8 * f[3:-1] - 8 * f[1:-3] + f[:-4]) / (12 * dx)
        d[1] = (f[2] - f[0]) / (2 * dx)
        d[-2] = (f[-1] - f[-3]) / (2 * dx)
        d[0] = (-3 * f[0] + 4 * f[1] - f[2]) / (2 * dx)
        d[-1] = (3 * f[-1] - 4 * f[-2] + f[-3]) / (2 * dx)
    else:
        d[1:-1] = (f[2:] - f[:-2]) / (2 * dx)
        d[0] = (f[1] - f[0]) / dx
        d[-1] = (f[-1] - f[-2]) / dx
    return d


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

@dataclass
class BlackCase:
    """A Black fixed-maturity smile test case parameterized by k."""

    name: str
    v_fn: Callable[[np.ndarray], np.ndarray]                 # v(k)
    v_prime_fn: Callable[[np.ndarray], np.ndarray] | None    # v'(k) = eta(k)
    v_double_prime_fn: Callable[[np.ndarray], np.ndarray] | None
    k_grid: np.ndarray
    tags: list = field(default_factory=list)


def build_black_k_cases(k: np.ndarray) -> list[BlackCase]:
    """
    Build Black test cases parameterized on a uniform k-grid.

    Cases:
      1. Constant vol: v(k) = 0.2
    """
    v0 = 0.2
    cases = [
        BlackCase(
            name="constant_vol_v02",
            v_fn=lambda k: np.full_like(k, v0),
            v_prime_fn=lambda k: np.zeros_like(k),
            v_double_prime_fn=lambda k: np.zeros_like(k),
            k_grid=k,
            tags=["analytic", "constant"],
        )
    ]
    return cases


def run_black_k_diagnostics(case: BlackCase, interior_frac: float = 0.96) -> dict:
    """
    Run all Black identity checks in the k-parameterization.
    """
    k = case.k_grid
    v = case.v_fn(k)
    v_k = case.v_prime_fn(k) if case.v_prime_fn else numerical_deriv(v, k)
    v_kk = case.v_double_prime_fn(k) if case.v_double_prime_fn else numerical_deriv(v_k, k)

    eta_vals = v_k  # eta(k) = v'(k)

    a = fukasawa_a(k, v)
    b = fukasawa_b(k, v)
    a_k = fukasawa_a_prime(k, v, v_k)
    b_k = fukasawa_b_prime(k, v, v_k)

    # CDF h_Q via two routes
    h_Q_formula = pricing_cdf_from_formula(k, v, v_k)
    h_Q_call = pricing_cdf_from_call(k, v, v_k)

    # CDF h_S via two routes
    h_S_formula = share_cdf_from_formula(k, v, v_k)
    h_S_put = share_cdf_from_put(k, v, v_k)

    # Butterfly factor
    BF = butterfly_factor_v(v, v_k, v_kk, a_k, b_k)

    # Density deformation in b and a coordinates
    # d(eta)/db = (d eta/dk) / (db/dk) = v_kk / b_k
    with np.errstate(divide='ignore', invalid='ignore'):
        eta_prime_b = np.where(np.abs(b_k) > 1e-15, v_kk / b_k, np.nan)
        eta_prime_a = np.where(np.abs(a_k) > 1e-15, v_kk / a_k, np.nan)

    m_b = density_deformation_b(eta_vals, eta_prime_b, b)
    m_a = density_deformation_a(eta_vals, eta_prime_a, a)

    # Verify: b_k * m_b = a_k * m_a = BF
    n = len(k)
    trim = max(1, int(n * (1 - interior_frac) / 2))
    sl = slice(trim, n - trim)

    bk_mb = b_k[sl] * m_b[sl]
    ak_ma = a_k[sl] * m_a[sl]

    density_id_res_bm = float(np.nanmax(np.abs(bk_mb - BF[sl])))
    density_id_res_am = float(np.nanmax(np.abs(ak_ma - BF[sl])))
    density_id_res_cross = float(np.nanmax(np.abs(bk_mb - ak_ma)))

    h_Q_residual = float(np.max(np.abs(h_Q_formula[sl] - h_Q_call[sl])))
    h_S_residual = float(np.max(np.abs(h_S_formula[sl] - h_S_put[sl])))

    return {
        "case": case.name,
        "h_Q_residual": h_Q_residual,
        "h_S_residual": h_S_residual,
        "density_identity_bm_BF": density_id_res_bm,
        "density_identity_am_BF": density_id_res_am,
        "density_identity_cross": density_id_res_cross,
        "min_a_k": float(np.min(a_k[sl])),
        "min_b_k": float(np.min(b_k[sl])),
        "min_m_b": float(np.nanmin(m_b[sl])),
        "min_m_a": float(np.nanmin(m_a[sl])),
        "min_BF": float(np.min(BF[sl])),
        "pass_h_Q": h_Q_residual < 1e-8,
        "pass_h_S": h_S_residual < 1e-8,
        "pass_density_identity": (density_id_res_bm < 1e-6
                                   and density_id_res_am < 1e-6),
        # Raw arrays
        "_k": k, "_v": v, "_a": a, "_b": b, "_eta": eta_vals,
        "_m_b": m_b, "_m_a": m_a, "_BF": BF,
        "_h_Q_formula": h_Q_formula, "_h_Q_call": h_Q_call,
        "_h_S_formula": h_S_formula, "_h_S_put": h_S_put,
    }
