"""
Tests for Experiment 2: Bachelier Fixed-Maturity Slice Verification.

Verifies:
  - Bachelier basis kernels c(y), p(y) and their derivatives
  - Wronskian W(c,p) = phi(y)
  - Linear operator Lq
  - eta and m consistency (two routes)
  - Butterfly formula C''(K) and sign equivalence
  - Equality solutions (Lq=0)
"""

import numpy as np
import pytest

from src.normal_utils import phi, Phi
from src.bachelier_utils import (
    bach_c, bach_p, bach_c_prime, bach_p_prime,
    bach_c_double_prime, bach_p_double_prime,
    wronskian, L_operator, bach_eta_from_q, bach_m_from_Lq,
    butterfly_C_double_K, build_bachelier_cases, run_bachelier_diagnostics,
    numerical_deriv,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def y_grid():
    return np.linspace(-4.0, 4.0, 5001)


@pytest.fixture
def y_interior():
    return np.linspace(-3.5, 3.5, 2001)


# ---------------------------------------------------------------------------
# Basis kernel tests
# ---------------------------------------------------------------------------

def test_bach_c_at_zero(y_interior):
    """c(0) = phi(0) = 1/sqrt(2*pi)."""
    y = np.array([0.0])
    assert abs(bach_c(y)[0] - phi(y)[0]) < 1e-14


def test_bach_p_at_zero(y_interior):
    """p(0) = phi(0)."""
    y = np.array([0.0])
    assert abs(bach_p(y)[0] - phi(y)[0]) < 1e-14


def test_bach_c_prime_analytic(y_interior):
    """c'(y) should be -Phi(-y)."""
    y = y_interior
    cp = bach_c_prime(y)
    assert np.max(np.abs(cp - (-Phi(-y)))) < 1e-14


def test_bach_p_prime_analytic(y_interior):
    """p'(y) should be Phi(y)."""
    y = y_interior
    pp = bach_p_prime(y)
    assert np.max(np.abs(pp - Phi(y))) < 1e-14


def test_bach_c_double_prime_analytic(y_interior):
    """c''(y) should be phi(y)."""
    y = y_interior
    cpp = bach_c_double_prime(y)
    assert np.max(np.abs(cpp - phi(y))) < 1e-14


def test_bach_p_double_prime_analytic(y_interior):
    """p''(y) should be phi(y)."""
    y = y_interior
    ppp = bach_p_double_prime(y)
    assert np.max(np.abs(ppp - phi(y))) < 1e-14


def test_wronskian_equals_phi(y_interior):
    """Wronskian W(c,p) = phi(y)."""
    y = y_interior
    W = wronskian(y)
    assert np.max(np.abs(W - phi(y))) < 1e-13, \
        f"Wronskian residual: {np.max(np.abs(W - phi(y))):.2e}"


def test_wronskian_positive(y_interior):
    """W > 0 confirms c and p are independent solutions."""
    y = y_interior
    W = wronskian(y)
    assert np.all(W > 0), "Wronskian must be positive"


def test_Lc_equals_zero(y_interior):
    """Lc = c'' + y*c' - c should be 0."""
    y = y_interior
    c = bach_c(y)
    cp = bach_c_prime(y)
    cpp = bach_c_double_prime(y)
    Lc = L_operator(c, cp, cpp, y)
    assert np.max(np.abs(Lc)) < 1e-12, f"max|Lc| = {np.max(np.abs(Lc)):.2e}"


def test_Lp_equals_zero(y_interior):
    """Lp = p'' + y*p' - p should be 0."""
    y = y_interior
    p = bach_p(y)
    pp = bach_p_prime(y)
    ppp = bach_p_double_prime(y)
    Lp = L_operator(p, pp, ppp, y)
    assert np.max(np.abs(Lp)) < 1e-12, f"max|Lp| = {np.max(np.abs(Lp)):.2e}"


# ---------------------------------------------------------------------------
# Constant-vol benchmark tests
# ---------------------------------------------------------------------------

def test_constant_vol_eta_zero(y_grid):
    """For constant q, eta(y) = -q'/(q - y*q') = 0 since q'=0."""
    y = y_grid
    s0 = 0.3
    q = np.full_like(y, 1.0 / s0)
    qp = np.zeros_like(y)
    eta_vals = bach_eta_from_q(q, qp, y)
    assert np.max(np.abs(eta_vals)) < 1e-14, "eta should be 0 for constant q"


def test_constant_vol_Lq_equals_minus_q(y_grid):
    """For constant q=1/s0, Lq = -q."""
    y = y_grid
    s0 = 0.3
    q = np.full_like(y, 1.0 / s0)
    qp = np.zeros_like(y)
    qpp = np.zeros_like(y)
    Lq = L_operator(q, qp, qpp, y)
    assert np.max(np.abs(Lq + q)) < 1e-14, "Lq should equal -q for constant q"


def test_constant_vol_m_equals_one(y_grid):
    """For constant q, m = -q*Lq/(q - y*q')^2 = -q*(-q)/q^2 = 1."""
    y = y_grid
    s0 = 0.3
    q = np.full_like(y, 1.0 / s0)
    qp = np.zeros_like(y)
    qpp = np.zeros_like(y)
    Lq = L_operator(q, qp, qpp, y)
    denom = q - y * qp
    m = bach_m_from_Lq(q, Lq, denom)
    assert np.max(np.abs(m - 1.0)) < 1e-13, f"m should be 1 for constant q, got max={np.max(m):.6f}"


def test_constant_vol_butterfly_positive(y_grid):
    """For constant q, C''(K) > 0 (Lq < 0)."""
    y = y_grid
    s0 = 0.3
    q = np.full_like(y, 1.0 / s0)
    qp = np.zeros_like(y)
    qpp = np.zeros_like(y)
    Lq = L_operator(q, qp, qpp, y)
    denom = q - y * qp
    C_dK = butterfly_C_double_K(phi(y), q, Lq, denom)
    assert np.all(C_dK >= 0), "C''(K) should be non-negative for constant vol"


# ---------------------------------------------------------------------------
# Gaussian-decaying q(y) = (1/0.3)*exp(-y^2/4) closed-form checks
# ---------------------------------------------------------------------------

def test_gaussian_decaying_eta_analytic(y_interior):
    """eta(y) = y/(2 + y^2) for q(y) = (1/s0)*exp(-y^2/4)."""
    y = y_interior
    s0 = 0.3
    q = (1.0 / s0) * np.exp(-y ** 2 / 4.0)
    qp = -(y / 2.0) * q
    eta_num = bach_eta_from_q(q, qp, y)
    eta_expected = y / (2.0 + y ** 2)
    assert np.max(np.abs(eta_num - eta_expected)) < 1e-12


def test_gaussian_decaying_Lq_analytic(y_interior):
    """Lq = -(1.5 + y^2/4)*q for the Gaussian-decaying case."""
    y = y_interior
    s0 = 0.3
    q = (1.0 / s0) * np.exp(-y ** 2 / 4.0)
    qp = -(y / 2.0) * q
    qpp = (-0.5 + y ** 2 / 4.0) * q
    Lq_num = L_operator(q, qp, qpp, y)
    Lq_expected = (-1.5 - y ** 2 / 4.0) * q
    assert np.max(np.abs(Lq_num - Lq_expected)) < 1e-10


def test_gaussian_decaying_denom_positive(y_interior):
    """q - y*q' = (1 + y^2/2)*q > 0 for all y."""
    y = y_interior
    s0 = 0.3
    q = (1.0 / s0) * np.exp(-y ** 2 / 4.0)
    qp = -(y / 2.0) * q
    denom = q - y * qp
    expected = (1.0 + y ** 2 / 2.0) * q
    assert np.max(np.abs(denom - expected)) < 1e-10
    assert np.all(denom > 0), "q - y*q' must be positive"


# ---------------------------------------------------------------------------
# Equality solution tests
# ---------------------------------------------------------------------------

def test_equality_Lq_zero_for_c_plus_p(y_grid):
    """For q = c + p, Lq should be 0 (equality solution)."""
    y = y_grid
    q = bach_c(y) + bach_p(y)
    qp = bach_c_prime(y) + bach_p_prime(y)
    qpp = bach_c_double_prime(y) + bach_p_double_prime(y)
    Lq = L_operator(q, qp, qpp, y)
    n = len(y)
    trim = int(0.02 * n)
    assert np.max(np.abs(Lq[trim:-trim])) < 1e-12, \
        f"Lq should be 0 for c+p equality solution, got {np.max(np.abs(Lq[trim:-trim])):.2e}"


def test_equality_m_zero_for_general_AB(y_grid):
    """For q = A*c + B*p, m should be 0 (zero butterfly density).

    Tolerance note: m = -q*Lq/denom^2 where denom=(A+B)*phi(y). Near |y|≈4,
    phi~1.3e-4 so denom^2~6.5e-8, amplifying machine-epsilon cancellation
    errors in Lq by ~q/denom^2 ≈ 4.4/6.5e-8 ≈ 6.8e7. Tolerance 1e-7 is
    appropriate for the 2% interior strip at |y|≤3.92.
    """
    y = y_grid
    A, B = 0.8, 1.1
    q = A * bach_c(y) + B * bach_p(y)
    qp = A * bach_c_prime(y) + B * bach_p_prime(y)
    qpp = A * bach_c_double_prime(y) + B * bach_p_double_prime(y)
    Lq = L_operator(q, qp, qpp, y)
    denom = q - y * qp
    m = bach_m_from_Lq(q, Lq, denom)
    n = len(y)
    trim = int(0.02 * n)
    assert np.max(np.abs(m[trim:-trim])) < 1e-7


def test_equality_butterfly_zero(y_grid):
    """C''(K) = 0 for equality solutions (Lq=0).

    Tolerance note: C''(K) = -(phi*q^3/denom^3)*Lq. Near |y|≈3.84 (2%-trim
    interior edge) the factor phi*q^3/denom^3 ≈ 1e8, amplifying machine-epsilon
    Lq residuals (~8.8e-16) to ~1e-7. Tolerance 1e-6 is appropriate.
    """
    y = y_grid
    q = bach_c(y) + bach_p(y)
    qp = bach_c_prime(y) + bach_p_prime(y)
    qpp = bach_c_double_prime(y) + bach_p_double_prime(y)
    Lq = L_operator(q, qp, qpp, y)
    denom = q - y * qp
    C_dK = butterfly_C_double_K(phi(y), q, Lq, denom)
    n = len(y)
    trim = int(0.02 * n)
    assert np.max(np.abs(C_dK[trim:-trim])) < 1e-6


# ---------------------------------------------------------------------------
# Full diagnostics
# ---------------------------------------------------------------------------

def test_all_cases_full_diagnostics(y_grid):
    """All cases should pass m two-routes and sign equivalence."""
    cases = build_bachelier_cases()
    for case in cases:
        result = run_bachelier_diagnostics(case, y_grid, interior_frac=0.96)
        assert result["pass_m_two_routes"], \
            f"m two-routes FAIL for {case.name}: res={result['m_residual_two_routes']:.2e}"
        assert result["pass_sign_equivalence"], \
            f"Sign equivalence FAIL for {case.name}"
        assert result["pass_admissibility"], \
            f"Admissibility FAIL for {case.name}: min_q={result['min_q']:.4f}"


def test_constant_vol_h_cdf(y_grid):
    """For constant vol, h(y) = Phi(y)."""
    cases = build_bachelier_cases()
    case = next(c for c in cases if c.name == "constant_vol_q")
    result = run_bachelier_diagnostics(case, y_grid, interior_frac=0.96)
    assert result["pass_h_cdf"], \
        f"h CDF residual too large: {result['h_cdf_residual']:.2e}"


def test_wronskian_all_y(y_grid):
    """Wronskian should equal phi on full grid."""
    y = y_grid
    W = wronskian(y)
    residual = np.max(np.abs(W - phi(y)))
    assert residual < 1e-12, f"Wronskian residual: {residual:.2e}"


def test_sign_equivalence_gaussian_decaying(y_grid):
    """C'' >= 0 iff Lq <= 0 for Gaussian-decaying case."""
    cases = build_bachelier_cases()
    case = next(c for c in cases if c.name == "gaussian_decaying_q")
    result = run_bachelier_diagnostics(case, y_grid, interior_frac=0.96)
    assert result["pass_sign_equivalence"], \
        f"Sign equivalence failed for gaussian_decaying: viol={result['sign_violations_C_vs_Lq']}"


def test_bach_c_positivity():
    """c(y) = phi(y) - y*Phi(-y) >= 0 for all y."""
    y = np.linspace(-10.0, 10.0, 1001)
    c = bach_c(y)
    assert np.all(c >= -1e-14), "bach_c(y) must be non-negative"


def test_bach_p_positivity():
    """p(y) = phi(y) + y*Phi(y) >= 0 for y >= 0; non-negative for all y."""
    y = np.linspace(-10.0, 10.0, 1001)
    p = bach_p(y)
    # p >= 0 for all y (at y=0: p(0)=phi(0)>0, and p is symmetric structure)
    assert np.all(p >= -1e-14), "bach_p(y) must be non-negative"


def test_numerical_deriv_accuracy():
    """Numerical derivative should reproduce known analytic derivative."""
    x = np.linspace(0.5, 3.5, 1001)
    f = np.sin(x)
    f_prime_num = numerical_deriv(f, x, order=4)
    f_prime_exact = np.cos(x)
    n = len(x)
    trim = int(0.01 * n)
    assert np.max(np.abs(f_prime_num[trim:-trim] - f_prime_exact[trim:-trim])) < 1e-8
