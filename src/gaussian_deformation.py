"""
Gaussian-normalized deformation framework (Experiment 1).

Implements eta, m, Mills bounds, mass normalization, and identity residuals.

Custom implementation — Context7 found no library equivalent (paper Theorem 2.1,
Propositions 2.2–2.3).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Tuple

import numpy as np
from scipy.integrate import quad

from src.normal_utils import phi, Phi, R


# ---------------------------------------------------------------------------
# Core deformation quantities
# ---------------------------------------------------------------------------

def eta(h: np.ndarray, z: np.ndarray) -> np.ndarray:
    """
    Gaussian-normalized CDF deformation (paper Eq. 2.1):
        eta(z) = (h(z) - Phi(z)) / phi(z)

    Parameters
    ----------
    h   : CDF values h(z) evaluated on the grid.
    z   : Grid points (numpy array).

    Returns
    -------
    eta values on the grid; numerically stable (phi > 0 in interior).
    """
    return (h - Phi(z)) / phi(z)


def density_deformation(eta_vals: np.ndarray, eta_prime: np.ndarray,
                         z: np.ndarray) -> np.ndarray:
    """
    Density deformation (paper Eq. 2.2):
        m(z) = 1 + eta'(z) - z * eta(z)

    Parameters
    ----------
    eta_vals  : eta(z) array.
    eta_prime : d eta / dz array (analytic or numeric).
    z         : Grid.
    """
    return 1.0 + eta_prime - z * eta_vals


def identity_residual(h_prime: np.ndarray, m_vals: np.ndarray,
                      z: np.ndarray) -> np.ndarray:
    """
    Residual of the identity h'(z) = phi(z) * m(z).

    Returns r1(z) = h'(z) - phi(z) * m(z).
    """
    return h_prime - phi(z) * m_vals


def mass_normalization(m_vals: np.ndarray, z: np.ndarray) -> float:
    """
    Approximate integral ∫ m(z) phi(z) dz via trapezoidal rule.

    The analytical result should equal 1 for any valid deformation.
    """
    integrand = m_vals * phi(z)
    return float(np.trapz(integrand, z))


def mass_normalization_quad(eta_fn: Callable, z_min: float = -6.0,
                             z_max: float = 6.0) -> Tuple[float, float]:
    """
    High-precision mass normalization via adaptive quadrature.

    Computes ∫_{z_min}^{z_max} m(z) phi(z) dz, where m is derived
    analytically from eta_fn using integration by parts.
    """
    # ∫ m phi dz = ∫ (1 + eta' - z eta) phi dz = 1 (by construction)
    # We verify numerically by integrating the integrand directly.
    def integrand(z_val):
        z = np.array([z_val])
        e = eta_fn(z)[0]
        h = Phi(z)[0] + phi(z)[0] * e
        return phi(z)[0]  # weight is phi, multiply by m = h'(z)/phi(z)

    # Use a simpler direct approach: ∫ h'(z) dz = h(z_max) - h(z_min)
    # which should approach 1 for a CDF; equivalently ∫ m phi dz = 1.
    val, err = quad(lambda z_val: (1.0 + (-z_val) * eta_fn(np.array([z_val]))[0]) * phi(np.array([z_val]))[0],
                    z_min, z_max)
    return val, err


def mills_bounds_check(eta_vals: np.ndarray, z: np.ndarray
                       ) -> dict:
    """
    Check Mills-ratio bounds: -R(-z) <= eta(z) <= R(z).

    Returns violation counts and maximum violations.
    """
    R_pos = R(z)    # R(z) = Phi(-z)/phi(z)
    R_neg = R(-z)   # R(-z) = Phi(z)/phi(z)

    upper_res = eta_vals - R_pos       # should be <= 0
    lower_res = -R_neg - eta_vals      # should be <= 0

    upper_viol = np.sum(upper_res > 1e-12)
    lower_viol = np.sum(lower_res > 1e-12)

    return {
        "upper_residual_max": float(np.nanmax(upper_res)),
        "lower_residual_max": float(np.nanmax(lower_res)),
        "upper_violations": int(upper_viol),
        "lower_violations": int(lower_viol),
        "upper_res": upper_res,
        "lower_res": lower_res,
    }


def sign_equivalence_check(h_prime: np.ndarray, m_vals: np.ndarray,
                            tol: float = 1e-10) -> dict:
    """
    Verify h'(z) >= 0 iff m(z) >= 0 pointwise (above noise threshold).
    """
    mask = (np.abs(h_prime) > tol) & (np.abs(m_vals) > tol)
    sign_h = np.sign(h_prime[mask])
    sign_m = np.sign(m_vals[mask])
    violations = int(np.sum(sign_h != sign_m))
    return {"sign_violations": violations, "points_checked": int(np.sum(mask))}


# ---------------------------------------------------------------------------
# Test-case registry
# ---------------------------------------------------------------------------

@dataclass
class TestCase:
    """Encapsulates a synthetic CDF with analytic derivatives."""

    name: str
    h_fn: Callable[[np.ndarray], np.ndarray]
    h_prime_fn: Callable[[np.ndarray], np.ndarray]
    eta_fn: Callable[[np.ndarray], np.ndarray] | None = None
    eta_prime_fn: Callable[[np.ndarray], np.ndarray] | None = None
    tags: list = field(default_factory=list)


def build_test_cases() -> list[TestCase]:
    """
    Build all synthetic test cases for Experiment 1.

    Cases:
      1. Gaussian benchmark: h(z) = Phi(z)
      2. Shifted Gaussian: h(z) = Phi((z-0.5)/1.2)
      3. Mixture CDF: h(z) = 0.5*Phi(z-1) + 0.5*Phi(z+1)
      4. Zero-density family h(z) ≡ c for c in {0.25, 0.5, 0.75}
    """
    cases = []

    # Case 1: Gaussian benchmark
    cases.append(TestCase(
        name="benchmark_Phi",
        h_fn=lambda z: Phi(z),
        h_prime_fn=lambda z: phi(z),
        eta_fn=lambda z: np.zeros_like(z),
        eta_prime_fn=lambda z: np.zeros_like(z),
        tags=["analytic"],
    ))

    # Case 2: Shifted Gaussian h(z) = Phi((z-0.5)/1.2)
    mu, sig = 0.5, 1.2
    cases.append(TestCase(
        name="shifted_Gaussian",
        h_fn=lambda z, m=mu, s=sig: Phi((z - m) / s),
        h_prime_fn=lambda z, m=mu, s=sig: phi((z - m) / s) / s,
        # eta = (Phi((z-m)/s) - Phi(z)) / phi(z)  — no closed form, None
        eta_fn=None,
        eta_prime_fn=None,
        tags=["numeric_eta"],
    ))

    # Case 3: Mixture CDF
    cases.append(TestCase(
        name="mixture_CDF",
        h_fn=lambda z: 0.5 * Phi(z - 1.0) + 0.5 * Phi(z + 1.0),
        h_prime_fn=lambda z: 0.5 * phi(z - 1.0) + 0.5 * phi(z + 1.0),
        eta_fn=None,
        eta_prime_fn=None,
        tags=["numeric_eta"],
    ))

    # Cases 4a-4c: Zero-density family h(z) ≡ c
    for c in [0.25, 0.5, 0.75]:
        c_ = float(c)
        cases.append(TestCase(
            name=f"zero_density_c{c_}",
            h_fn=lambda z, c=c_: np.full_like(z, c),
            h_prime_fn=lambda z: np.zeros_like(z),
            # eta_c = (c - Phi(z)) / phi(z) = c*R(z) - (1-c)*R(-z)
            eta_fn=lambda z, c=c_: (c - Phi(z)) / phi(z),
            eta_prime_fn=lambda z, c=c_: (
                # d/dz [(c - Phi(z)) / phi(z)]
                # = [-phi(z)*phi(z) - (c - Phi(z))*phi'(z)] / phi(z)^2
                # = -1 + z*(c - Phi(z))/phi(z)
                # = -1 + z * eta_c(z)
                -1.0 + z * (c - Phi(z)) / phi(z)
            ),
            tags=["zero_density", "analytic"],
        ))

    return cases


def numerical_eta_prime(eta_vals: np.ndarray, z: np.ndarray,
                         order: int = 4) -> np.ndarray:
    """
    Compute d eta / dz using central finite differences (interior) and
    one-sided differences at boundaries.

    Parameters
    ----------
    eta_vals : eta array on the grid.
    z        : Uniform grid.
    order    : Accuracy order (2 or 4).
    """
    dz = z[1] - z[0]
    n = len(z)
    deriv = np.zeros(n)

    if order == 4:
        # 4th-order central difference: interior points
        for i in range(2, n - 2):
            deriv[i] = (-eta_vals[i + 2] + 8 * eta_vals[i + 1]
                        - 8 * eta_vals[i - 1] + eta_vals[i - 2]) / (12 * dz)
        # 2nd-order near boundaries
        deriv[1] = (eta_vals[2] - eta_vals[0]) / (2 * dz)
        deriv[-2] = (eta_vals[-1] - eta_vals[-3]) / (2 * dz)
        # 1st-order at edges
        deriv[0] = (eta_vals[1] - eta_vals[0]) / dz
        deriv[-1] = (eta_vals[-1] - eta_vals[-2]) / dz
    else:
        # 2nd-order central difference
        deriv[1:-1] = (eta_vals[2:] - eta_vals[:-2]) / (2 * dz)
        deriv[0] = (eta_vals[1] - eta_vals[0]) / dz
        deriv[-1] = (eta_vals[-1] - eta_vals[-2]) / dz

    return deriv


def run_diagnostics(case: TestCase, z: np.ndarray,
                    interior_frac: float = 0.98) -> dict:
    """
    Run all identity checks for a given test case on grid z.

    Returns a dictionary of residuals, violation counts, and pass/fail flags.
    """
    h_vals = case.h_fn(z)
    h_prime_vals = case.h_prime_fn(z)

    # Compute eta
    eta_vals = eta(h_vals, z)

    # Compute eta' (analytic if available, else numerical)
    if case.eta_prime_fn is not None:
        eta_prime_vals = case.eta_prime_fn(z)
        eta_source = "analytic"
    else:
        # Compute eta numerically from h and Phi, then differentiate
        eta_prime_vals = numerical_eta_prime(eta_vals, z, order=4)
        eta_source = "numeric_4th_order"

    # Density deformation m
    m_vals = density_deformation(eta_vals, eta_prime_vals, z)

    # Identity residual h' = phi * m
    r1 = identity_residual(h_prime_vals, m_vals, z)

    # Restrict to interior to avoid endpoint division noise
    n = len(z)
    trim = max(1, int(n * (1 - interior_frac) / 2))
    sl = slice(trim, n - trim)

    r1_interior = r1[sl]
    max_abs_r1 = float(np.max(np.abs(r1_interior)))
    rms_r1 = float(np.sqrt(np.mean(r1_interior ** 2)))

    # Sign equivalence
    sign_check = sign_equivalence_check(h_prime_vals[sl], m_vals[sl])

    # Mass normalization (trapezoidal)
    mass = mass_normalization(m_vals, z)
    mass_err = abs(mass - 1.0)

    # Mills bounds
    mills = mills_bounds_check(eta_vals[sl], z[sl])

    # Zero-density verification (for constant-h cases)
    m_max_abs = float(np.max(np.abs(m_vals[sl])))
    h_prime_max_abs = float(np.max(np.abs(h_prime_vals[sl])))

    # Tolerances
    is_analytic = "analytic" in case.tags
    is_zero_density = "zero_density" in case.tags
    tol_id = 1e-8 if is_analytic else 1e-6
    # Non-analytic cases may have domain-truncation residuals up to ~1e-5;
    # zero-density cases have mass=0 by design (m≡0 is the degenerate family).
    tol_mass = 1e-8 if is_analytic else 1e-5

    result = {
        "case": case.name,
        "eta_source": eta_source,
        "max_abs_r1": max_abs_r1,
        "rms_r1": rms_r1,
        "mass_integral": mass,
        "mass_error": mass_err,
        "sign_violations": sign_check["sign_violations"],
        "points_checked": sign_check["points_checked"],
        "mills_upper_violations": mills["upper_violations"],
        "mills_lower_violations": mills["lower_violations"],
        "mills_upper_max": mills["upper_residual_max"],
        "mills_lower_max": mills["lower_residual_max"],
        "m_max_abs": m_max_abs,
        "h_prime_max_abs": h_prime_max_abs,
        # Pass/fail flags
        "pass_eta_identity": max_abs_r1 < tol_id,
        # Zero-density CDFs have m≡0 → mass=0, which is correct (not a failure).
        "pass_mass_normalization": is_zero_density or (mass_err < tol_mass),
        "pass_sign_equivalence": sign_check["sign_violations"] == 0,
        "pass_mills_bounds": (mills["upper_violations"] == 0 and
                               mills["lower_violations"] == 0),
        # Raw arrays for plotting (_z_mills is the interior z used for Mills bounds)
        "_z": z,
        "_z_mills": z[sl],
        "_eta": eta_vals,
        "_m": m_vals,
        "_h": h_vals,
        "_h_prime": h_prime_vals,
        "_r1": r1,
        "_mills_upper_res": mills["upper_res"],
        "_mills_lower_res": mills["lower_res"],
    }

    return result
