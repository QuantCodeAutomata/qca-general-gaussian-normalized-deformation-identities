"""
Bachelier option-pricing deformation framework (Experiment 2).

Implements:
  - Unit-scale Bachelier kernels c(y) and p(y)
  - Reciprocal-scale q(y) = 1/s(y) and related diagnostics
  - Linear operator Lq = q'' + y*q' - q
  - eta and m in q-parameterization
  - Butterfly formula C''(K)
  - Equality solutions c, p with Wronskian verification

Custom implementation — Context7 found no library equivalent
(paper Propositions 3.1–3.2, Theorem 3.3, Proposition 3.4).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Tuple

import numpy as np
from scipy.stats import norm

from src.normal_utils import phi, Phi


# ---------------------------------------------------------------------------
# Bachelier basis kernels
# ---------------------------------------------------------------------------

def bach_c(y: np.ndarray) -> np.ndarray:
    """
    Bachelier unit call kernel: c(y) = phi(y) - y*Phi(-y).

    This is s*C(K)/s = c(y) evaluated at y=(K-F)/s.
    c(y) satisfies L c = 0.
    """
    return phi(y) - y * Phi(-y)


def bach_p(y: np.ndarray) -> np.ndarray:
    """
    Bachelier unit put kernel: p(y) = phi(y) + y*Phi(y).

    p(y) satisfies L p = 0.
    """
    return phi(y) + y * Phi(y)


def bach_c_prime(y: np.ndarray) -> np.ndarray:
    """Analytic derivative of c(y): c'(y) = -Phi(-y) - y*phi(y) + Phi(-y) = ... """
    # c(y) = phi(y) - y*Phi(-y)
    # c'(y) = phi'(y) - Phi(-y) - y*(-phi(y))
    #       = -y*phi(y) - Phi(-y) + y*phi(y)
    #       = -Phi(-y)
    return -Phi(-y)


def bach_p_prime(y: np.ndarray) -> np.ndarray:
    """Analytic derivative of p(y)."""
    # p(y) = phi(y) + y*Phi(y)
    # p'(y) = phi'(y) + Phi(y) + y*phi(y)
    #       = -y*phi(y) + Phi(y) + y*phi(y)
    #       = Phi(y)
    return Phi(y)


def bach_c_double_prime(y: np.ndarray) -> np.ndarray:
    """Second derivative c''(y) = phi(y)."""
    return phi(y)


def bach_p_double_prime(y: np.ndarray) -> np.ndarray:
    """Second derivative p''(y) = phi(y)."""
    return phi(y)


def wronskian(y: np.ndarray) -> np.ndarray:
    """
    Wronskian W(c, p)(y) = c(y)*p'(y) - c'(y)*p(y).

    Should equal phi(y) > 0 (confirming c, p are independent solutions of Lq=0).
    """
    return bach_c(y) * bach_p_prime(y) - bach_c_prime(y) * bach_p(y)


# ---------------------------------------------------------------------------
# Operator L and q-parameterization
# ---------------------------------------------------------------------------

def L_operator(q: np.ndarray, q_prime: np.ndarray, q_double_prime: np.ndarray,
               y: np.ndarray) -> np.ndarray:
    """
    Linear butterfly operator: Lq = q'' + y*q' - q.

    C''(K) >= 0  iff  Lq <= 0.
    """
    return q_double_prime + y * q_prime - q


def bach_eta_from_q(q: np.ndarray, q_prime: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Deformation from reciprocal scale (paper Proposition 3.1):
        eta(y) = -q'(y) / (q(y) - y*q'(y))
    """
    denom = q - y * q_prime
    return -q_prime / denom


def bach_m_from_Lq(q: np.ndarray, Lq: np.ndarray, q_minus_y_qp: np.ndarray
                   ) -> np.ndarray:
    """
    Density deformation from reciprocal scale:
        m(y) = -q(y) * Lq(y) / (q(y) - y*q'(y))^2
    """
    return -q * Lq / (q_minus_y_qp ** 2)


def butterfly_C_double_K(phi_y: np.ndarray, q: np.ndarray,
                          Lq: np.ndarray, q_minus_y_qp: np.ndarray) -> np.ndarray:
    """
    Bachelier butterfly density (paper Theorem 3.3):
        C''(K) = -(phi(y) * q^3 / (q - y*q')^3) * Lq
    """
    return -(phi_y * q ** 3 / (q_minus_y_qp ** 3)) * Lq


def numerical_deriv(f: np.ndarray, x: np.ndarray, order: int = 4) -> np.ndarray:
    """4th-order central finite difference, 2nd-order at near-boundary."""
    dx = x[1] - x[0]
    n = len(f)
    d = np.zeros(n)
    if order == 4:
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
class BachelierCase:
    """A reciprocal-scale Bachelier test case."""

    name: str
    q_fn: Callable[[np.ndarray], np.ndarray]
    q_prime_fn: Callable[[np.ndarray], np.ndarray] | None = None
    q_double_prime_fn: Callable[[np.ndarray], np.ndarray] | None = None
    Lq_fn: Callable[[np.ndarray], np.ndarray] | None = None
    eta_fn_analytic: Callable[[np.ndarray], np.ndarray] | None = None
    tags: list = field(default_factory=list)


def build_bachelier_cases() -> list[BachelierCase]:
    """
    Build all Bachelier test cases for Experiment 2.

    Cases:
      1. Constant normal-vol: q(y) = 1/0.3
      2. Gaussian-decaying q: q(y) = (1/0.3)*exp(-y^2/4)
      3. Equality slice: q(y) = c(y) + p(y)
      4. General equality family: q(y) = A*c(y) + B*p(y)  A=0.8, B=1.1
    """
    s0 = 0.3
    cases = []

    # Case 1: Constant vol
    cases.append(BachelierCase(
        name="constant_vol_q",
        q_fn=lambda y: np.full_like(y, 1.0 / s0),
        q_prime_fn=lambda y: np.zeros_like(y),
        q_double_prime_fn=lambda y: np.zeros_like(y),
        Lq_fn=lambda y: -np.full_like(y, 1.0 / s0),  # Lq = -q
        eta_fn_analytic=lambda y: np.zeros_like(y),
        tags=["analytic", "flat"],
    ))

    # Case 2: Gaussian-decaying reciprocal scale
    # q(y) = (1/0.3) * exp(-y^2/4)
    # q'(y) = -(y/2)*q(y)
    # q''(y) = (-1/2 + y^2/4)*q(y)
    # Lq = q'' + y*q' - q = (-1/2 + y^2/4 - y^2/2 - 1)*q = (-3/2 - y^2/4)*q
    # eta(y) = -q' / (q - y*q') = (y/2)*q / (q + y^2/2*q) = (y/2)/(1+y^2/2) = y/(2+y^2)
    q2 = lambda y: (1.0 / s0) * np.exp(-y ** 2 / 4.0)
    cases.append(BachelierCase(
        name="gaussian_decaying_q",
        q_fn=q2,
        q_prime_fn=lambda y: -(y / 2.0) * q2(y),
        q_double_prime_fn=lambda y: (-0.5 + y ** 2 / 4.0) * q2(y),
        Lq_fn=lambda y: (-1.5 - y ** 2 / 4.0) * q2(y),
        eta_fn_analytic=lambda y: y / (2.0 + y ** 2),
        tags=["analytic"],
    ))

    # Case 3: Equality slice q(y) = c(y) + p(y)  -> Lq = 0
    cases.append(BachelierCase(
        name="equality_c_plus_p",
        q_fn=lambda y: bach_c(y) + bach_p(y),
        q_prime_fn=lambda y: bach_c_prime(y) + bach_p_prime(y),
        q_double_prime_fn=lambda y: bach_c_double_prime(y) + bach_p_double_prime(y),
        Lq_fn=lambda y: np.zeros_like(y),  # Lq = 0 by definition
        eta_fn_analytic=None,
        tags=["equality", "analytic"],
    ))

    # Case 4: General equality family A*c + B*p
    A, B = 0.8, 1.1
    cases.append(BachelierCase(
        name=f"equality_A{A}_B{B}",
        q_fn=lambda y, A=A, B=B: A * bach_c(y) + B * bach_p(y),
        q_prime_fn=lambda y, A=A, B=B: A * bach_c_prime(y) + B * bach_p_prime(y),
        q_double_prime_fn=lambda y, A=A, B=B: (A * bach_c_double_prime(y) +
                                                 B * bach_p_double_prime(y)),
        Lq_fn=lambda y: np.zeros_like(y),
        eta_fn_analytic=None,
        tags=["equality", "analytic"],
    ))

    return cases


def run_bachelier_diagnostics(case: BachelierCase, y: np.ndarray,
                               interior_frac: float = 0.96) -> dict:
    """
    Run all Bachelier identity checks for a given test case.
    """
    q = case.q_fn(y)

    # Compute q', q'' — analytic if available, else numeric
    if case.q_prime_fn is not None:
        qp = case.q_prime_fn(y)
        qpp = case.q_double_prime_fn(y)
        deriv_source = "analytic"
    else:
        qp = numerical_deriv(q, y, order=4)
        qpp = numerical_deriv(qp, y, order=4)
        deriv_source = "numeric"

    # Denominator: q - y*q'
    denom = q - y * qp

    # Admissibility checks
    min_q = float(np.min(q))
    min_denom = float(np.min(denom))

    # Operator Lq
    if case.Lq_fn is not None:
        Lq = case.Lq_fn(y)
        Lq_source = "analytic"
    else:
        Lq = L_operator(q, qp, qpp, y)
        Lq_source = "numeric"

    # eta from q-formula
    eta_q = bach_eta_from_q(q, qp, y)

    # m from Lq formula
    m_Lq = bach_m_from_Lq(q, Lq, denom)

    # m from eta formula: 1 + eta' - y*eta
    eta_prime = numerical_deriv(eta_q, y, order=4)
    m_eta = 1.0 + eta_prime - y * eta_q

    # Butterfly C''(K)
    phi_y = phi(y)
    C_double_K = butterfly_C_double_K(phi_y, q, Lq, denom)

    # Also compute eta analytically if available
    if case.eta_fn_analytic is not None:
        eta_analytic = case.eta_fn_analytic(y)
        eta_max_res = float(np.max(np.abs(eta_q - eta_analytic)))
    else:
        eta_analytic = None
        eta_max_res = np.nan

    # m comparison (two routes)
    n = len(y)
    trim = max(1, int(n * (1 - interior_frac) / 2))
    sl = slice(trim, n - trim)

    m_residual = float(np.max(np.abs(m_Lq[sl] - m_eta[sl])))

    # Lq analytic vs numeric (if both available)
    if case.Lq_fn is not None and deriv_source == "analytic":
        Lq_numeric = L_operator(q, qp, qpp, y)
        Lq_residual = float(np.max(np.abs(Lq[sl] - Lq_numeric[sl])))
    else:
        Lq_residual = np.nan

    # Sign equivalence: C'' >= 0 iff Lq <= 0
    mask = (np.abs(C_double_K[sl]) > 1e-12) & (np.abs(Lq[sl]) > 1e-12)
    sign_C = np.sign(C_double_K[sl][mask])
    sign_Lq = np.sign(-Lq[sl][mask])  # C'' >= 0 iff -Lq >= 0
    sign_viol = int(np.sum(sign_C != sign_Lq))

    # Wronskian check (only for equality cases)
    W_vals = wronskian(y[sl])
    phi_sl = phi(y[sl])
    W_residual = float(np.max(np.abs(W_vals - phi_sl)))

    # Bachelier call price along y-grid: C(K(y)) = s(y) * c(y) = c(y)/q(y)
    s = 1.0 / q
    C_y = s * bach_c(y)
    # K(y) = y * s(y) = y / q(y)  (F=0 convention)
    K_y = y / q
    K_prime = denom / (q ** 2)

    # C'(K) = C_y / K_prime
    C_y_prime = numerical_deriv(C_y, y, order=4)
    C_prime_K = C_y_prime / K_prime

    # h(y) = 1 + C'(K) (call derivative w.r.t K, undiscounted, F=0)
    # should equal Phi(y) + phi(y)*eta
    h_from_deriv = 1.0 + C_prime_K
    h_from_eta = Phi(y) + phi(y) * eta_q
    h_residual = float(np.max(np.abs(h_from_deriv[sl] - h_from_eta[sl])))

    is_equality = "equality" in case.tags
    is_flat = "flat" in case.tags

    return {
        "case": case.name,
        "deriv_source": deriv_source,
        "Lq_source": Lq_source,
        "min_q": min_q,
        "min_denom": min_denom,
        "m_residual_two_routes": m_residual,
        "Lq_residual": Lq_residual,
        "eta_analytic_max_res": eta_max_res,
        "sign_violations_C_vs_Lq": sign_viol,
        "wronskian_residual": W_residual,
        "h_cdf_residual": h_residual,
        "min_Lq": float(np.min(Lq[sl])),
        "max_Lq": float(np.max(Lq[sl])),
        "pass_admissibility": (min_q > 0) and (min_denom > 0),
        "pass_m_two_routes": m_residual < 1e-5,
        "pass_sign_equivalence": sign_viol == 0,
        "pass_wronskian": W_residual < 1e-8,
        "pass_h_cdf": h_residual < 1e-5,
        # Raw arrays for plotting
        "_y": y,
        "_q": q,
        "_denom": denom,
        "_eta": eta_q,
        "_m_Lq": m_Lq,
        "_m_eta": m_eta,
        "_Lq": Lq,
        "_C_double_K": C_double_K,
        "_C_y": C_y,
        "_K_y": K_y,
    }
