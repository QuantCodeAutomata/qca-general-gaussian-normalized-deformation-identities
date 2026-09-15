"""
Tests for Experiment 3: Black Fixed-Maturity Verification.

Verifies:
  - Fukasawa coordinates a(k), b(k) and their derivatives
  - Normalized Black call/put prices
  - Pricing/share CDF recovery via two routes
  - Density identity b'*m_b = a'*m_a = BF
  - Direct one-coordinate representation A(b)
  - ODE reconstruction admissibility and eta recovery
"""

import numpy as np
import pytest

from src.normal_utils import phi, Phi, R
from src.black_coords import (
    fukasawa_a, fukasawa_b, fukasawa_a_prime, fukasawa_b_prime,
    black_call, black_put, pricing_cdf_from_formula, pricing_cdf_from_call,
    share_cdf_from_formula, share_cdf_from_put,
    density_deformation_b, density_deformation_a,
    butterfly_factor_v, numerical_deriv,
)
from src.reconstruction import (
    direct_one_coord, admissibility_check_eta_b, reconstruct_smile_ode,
    verify_reconstructed_eta, build_common_k_grid,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def k_grid():
    return np.linspace(-2.0, 2.0, 4001)


@pytest.fixture
def b_grid():
    return np.linspace(-4.0, 4.0, 4001)


@pytest.fixture
def k_interior():
    return np.linspace(-1.5, 1.5, 2001)


# ---------------------------------------------------------------------------
# Fukasawa coordinates (constant vol)
# ---------------------------------------------------------------------------

def test_fukasawa_ab_at_atm():
    """At k=0, a=-v/2 and b=v/2."""
    k = np.array([0.0])
    v = np.array([0.2])
    a = fukasawa_a(k, v)
    b = fukasawa_b(k, v)
    assert abs(a[0] - (-v[0] / 2.0)) < 1e-14
    assert abs(b[0] - v[0] / 2.0) < 1e-14


def test_fukasawa_b_minus_a_equals_v():
    """b - a = v(k)."""
    k = np.linspace(-1.0, 1.0, 101)
    v = 0.2 + 0.02 * k
    a = fukasawa_a(k, v)
    b = fukasawa_b(k, v)
    assert np.max(np.abs((b - a) - v)) < 1e-14


def test_fukasawa_a_prime_constant_vol(k_grid):
    """For constant v, a'=b'=1/v."""
    k = k_grid
    v0 = 0.2
    v = np.full_like(k, v0)
    v_k = np.zeros_like(k)
    a_k = fukasawa_a_prime(k, v, v_k)
    b_k = fukasawa_b_prime(k, v, v_k)
    assert np.max(np.abs(a_k - 1.0 / v0)) < 1e-14
    assert np.max(np.abs(b_k - 1.0 / v0)) < 1e-14


def test_fukasawa_a_prime_b_prime_formula(k_interior):
    """For v(k) = 0.2*exp(-k^2/8), verify a' and b' via chain rule."""
    k = k_interior
    v = 0.2 * np.exp(-k ** 2 / 8.0)
    v_k = 0.2 * (-k / 4.0) * np.exp(-k ** 2 / 8.0)
    a_k = fukasawa_a_prime(k, v, v_k)
    b_k = fukasawa_b_prime(k, v, v_k)
    # Numeric cross-check
    a = fukasawa_a(k, v)
    b = fukasawa_b(k, v)
    a_k_num = numerical_deriv(a, k, order=4)
    b_k_num = numerical_deriv(b, k, order=4)
    n = len(k)
    trim = int(0.02 * n)
    assert np.max(np.abs(a_k[trim:-trim] - a_k_num[trim:-trim])) < 1e-6
    assert np.max(np.abs(b_k[trim:-trim] - b_k_num[trim:-trim])) < 1e-6


# ---------------------------------------------------------------------------
# Black call/put prices
# ---------------------------------------------------------------------------

def test_black_call_positive(k_grid):
    """Normalized Black call price must be non-negative."""
    k = k_grid
    v = np.full_like(k, 0.2)
    c = black_call(k, v)
    assert np.all(c >= -1e-12)


def test_put_call_parity(k_interior):
    """c - p = 1 - exp(k) for normalized prices (F=1 convention)."""
    k = k_interior
    v = np.full_like(k, 0.2)
    c = black_call(k, v)
    p = black_put(k, v)
    # Put-call parity: c - p = Phi(-a) - exp(k)*Phi(-b) - (exp(k)*Phi(b) - Phi(a))
    # = (Phi(-a) + Phi(a)) - exp(k)*(Phi(-b) + Phi(b)) = 1 - exp(k)
    lhs = c - p
    rhs = 1.0 - np.exp(k)
    assert np.max(np.abs(lhs - rhs)) < 1e-14


# ---------------------------------------------------------------------------
# CDF recovery
# ---------------------------------------------------------------------------

def test_h_Q_two_routes_constant_vol(k_grid):
    """h_Q via formula and via call derivative should agree for constant vol."""
    k = k_grid
    v0 = 0.2
    v = np.full_like(k, v0)
    v_k = np.zeros_like(k)
    h_Q_f = pricing_cdf_from_formula(k, v, v_k)
    h_Q_c = pricing_cdf_from_call(k, v, v_k)
    n = len(k)
    trim = int(0.02 * n)
    assert np.max(np.abs(h_Q_f[trim:-trim] - h_Q_c[trim:-trim])) < 1e-10


def test_h_S_two_routes_constant_vol(k_grid):
    """h_S via formula and via put should agree for constant vol."""
    k = k_grid
    v0 = 0.2
    v = np.full_like(k, v0)
    v_k = np.zeros_like(k)
    h_S_f = share_cdf_from_formula(k, v, v_k)
    h_S_p = share_cdf_from_put(k, v, v_k)
    n = len(k)
    trim = int(0.02 * n)
    assert np.max(np.abs(h_S_f[trim:-trim] - h_S_p[trim:-trim])) < 1e-10


def test_h_Q_equals_Phi_b_constant_vol(k_grid):
    """For eta=0 (constant vol), h_Q = Phi(b)."""
    k = k_grid
    v0 = 0.2
    v = np.full_like(k, v0)
    v_k = np.zeros_like(k)
    b = fukasawa_b(k, v)
    h_Q_f = pricing_cdf_from_formula(k, v, v_k)
    assert np.max(np.abs(h_Q_f - Phi(b))) < 1e-14


def test_h_S_equals_Phi_a_constant_vol(k_grid):
    """For eta=0, h_S = Phi(a)."""
    k = k_grid
    v0 = 0.2
    v = np.full_like(k, v0)
    v_k = np.zeros_like(k)
    a = fukasawa_a(k, v)
    h_S_f = share_cdf_from_formula(k, v, v_k)
    assert np.max(np.abs(h_S_f - Phi(a))) < 1e-14


# ---------------------------------------------------------------------------
# Butterfly factor
# ---------------------------------------------------------------------------

def test_BF_constant_vol(k_interior):
    """For constant vol, BF = v'' + v*a'*b' = 0 + v0*(1/v0)^2 = 1/v0."""
    k = k_interior
    v0 = 0.2
    v = np.full_like(k, v0)
    v_k = np.zeros_like(k)
    v_kk = np.zeros_like(k)
    a_k = fukasawa_a_prime(k, v, v_k)
    b_k = fukasawa_b_prime(k, v, v_k)
    BF = butterfly_factor_v(v, v_k, v_kk, a_k, b_k)
    assert np.max(np.abs(BF - 1.0 / v0)) < 1e-12


def test_density_identity_constant_vol(k_grid):
    """b'*m_b = a'*m_a = BF for constant vol."""
    k = k_grid
    v0 = 0.2
    v = np.full_like(k, v0)
    v_k = np.zeros_like(k)
    v_kk = np.zeros_like(k)
    a_k = fukasawa_a_prime(k, v, v_k)
    b_k = fukasawa_b_prime(k, v, v_k)
    a = fukasawa_a(k, v)
    b = fukasawa_b(k, v)
    BF = butterfly_factor_v(v, v_k, v_kk, a_k, b_k)
    # eta_prime_b = v_kk/b_k
    eta_prime_b = np.where(np.abs(b_k) > 1e-15, v_kk / b_k, np.nan)
    eta_prime_a = np.where(np.abs(a_k) > 1e-15, v_kk / a_k, np.nan)
    m_b = density_deformation_b(v_k, eta_prime_b, b)
    m_a = density_deformation_a(v_k, eta_prime_a, a)
    n = len(k)
    trim = int(0.02 * n)
    assert np.nanmax(np.abs(b_k[trim:-trim] * m_b[trim:-trim] - BF[trim:-trim])) < 1e-12
    assert np.nanmax(np.abs(a_k[trim:-trim] * m_a[trim:-trim] - BF[trim:-trim])) < 1e-12


# ---------------------------------------------------------------------------
# Direct one-coordinate representation
# ---------------------------------------------------------------------------

def test_direct_one_coord_v_positive(b_grid):
    """v(b) = b - A(b) must be positive."""
    A_fn = lambda b: b - 0.2 - 0.02 * np.tanh(b)
    A_prime_fn = lambda b: 1.0 - 0.02 / np.cosh(b) ** 2
    result = direct_one_coord(b_grid, A_fn, A_prime_fn)
    assert np.all(result["v"] > 0), "v(b) must be positive"


def test_direct_one_coord_dk_db_positive(b_grid):
    """dk/db = b - A*A' must be positive for invertibility."""
    A_fn = lambda b: b - 0.2 - 0.02 * np.tanh(b)
    A_prime_fn = lambda b: 1.0 - 0.02 / np.cosh(b) ** 2
    result = direct_one_coord(b_grid, A_fn, A_prime_fn)
    assert np.all(result["dk_db"] > 0), "dk/db must be positive"


def test_direct_one_coord_eta_consistent(b_grid):
    """eta from direct formula and chain rule dv/dk should agree."""
    A_fn = lambda b: b - 0.2 - 0.02 * np.tanh(b)
    A_prime_fn = lambda b: 1.0 - 0.02 / np.cosh(b) ** 2
    result = direct_one_coord(b_grid, A_fn, A_prime_fn)
    assert result["pass_eta_consistency"], \
        f"eta inconsistency: {result['eta_residual']:.2e}"


def test_direct_one_coord_k_formula(b_grid):
    """k(b) = (b^2 - A(b)^2)/2 = b*v - v^2/2."""
    A_fn = lambda b: b - 0.2 - 0.02 * np.tanh(b)
    A_prime_fn = lambda b: 1.0 - 0.02 / np.cosh(b) ** 2
    result = direct_one_coord(b_grid, A_fn, A_prime_fn)
    b = b_grid
    A = A_fn(b)
    v = result["v"]
    k_formula1 = (b ** 2 - A ** 2) / 2.0
    k_formula2 = b * v - v ** 2 / 2.0
    assert np.max(np.abs(k_formula1 - k_formula2)) < 1e-14
    assert np.max(np.abs(result["k"] - k_formula1)) < 1e-14


# ---------------------------------------------------------------------------
# ODE reconstruction
# ---------------------------------------------------------------------------

def test_ode_admissibility_check():
    """Gaussian eta(b)=0.1*exp(-b^2/2) should pass Mills and M_b checks."""
    b = np.linspace(-4.0, 4.0, 2001)
    eta_fn = lambda b_arr: 0.1 * np.exp(-b_arr ** 2 / 2.0)
    admiss = admissibility_check_eta_b(eta_fn, b)
    assert admiss["pass_mills"], "Gaussian eta should satisfy Mills bounds"
    assert admiss["pass_M_b"], \
        f"Gaussian eta should have M_b >= 0, got min={admiss['M_b_min']:.4f}"


def test_ode_reconstruction_success():
    """ODE should integrate successfully."""
    b = np.linspace(-4.0, 4.0, 401)
    eta_fn = lambda b_arr: 0.1 * np.exp(-b_arr ** 2 / 2.0)
    recon = reconstruct_smile_ode(eta_fn, b, v0=0.2)
    assert recon["ode_success"], "ODE reconstruction should succeed"


def test_ode_reconstruction_positive_v():
    """Reconstructed v(b) must be positive."""
    b = np.linspace(-4.0, 4.0, 401)
    eta_fn = lambda b_arr: 0.1 * np.exp(-b_arr ** 2 / 2.0)
    recon = reconstruct_smile_ode(eta_fn, b, v0=0.2)
    assert recon["min_v"] > 0, f"v must be positive, got min={recon['min_v']:.4f}"


def test_ode_reconstruction_monotone_k():
    """dk/db must be positive (invertible parametric map)."""
    b = np.linspace(-4.0, 4.0, 401)
    eta_fn = lambda b_arr: 0.1 * np.exp(-b_arr ** 2 / 2.0)
    recon = reconstruct_smile_ode(eta_fn, b, v0=0.2)
    assert recon["min_dk_db"] > 0, \
        f"dk/db must be positive for invertibility, got min={recon['min_dk_db']:.4f}"


def test_ode_initial_condition():
    """v(0) should match the specified initial condition."""
    b = np.linspace(-4.0, 4.0, 401)
    eta_fn = lambda b_arr: 0.1 * np.exp(-b_arr ** 2 / 2.0)
    v0 = 0.2
    recon = reconstruct_smile_ode(eta_fn, b, v0=v0)
    b0_idx = np.argmin(np.abs(recon["b"]))
    assert abs(recon["v"][b0_idx] - v0) < 1e-8, \
        f"Initial condition violated: v(0)={recon['v'][b0_idx]:.6f}, expected {v0}"


def test_build_common_k_grid_subset():
    """Common k-grid should be a subset of the target."""
    b = np.linspace(-4.0, 4.0, 401)
    eta_fn = lambda b_arr: 0.1 * np.exp(-b_arr ** 2 / 2.0)
    recon = reconstruct_smile_ode(eta_fn, b, v0=0.2)
    k_target = np.linspace(-2.0, 2.0, 201)
    k_common, v_common = build_common_k_grid(recon["k"], k_target, recon["v"])
    assert len(k_common) > 0
    assert k_common[0] >= k_target[0] - 1e-10
    assert k_common[-1] <= k_target[-1] + 1e-10


def test_M_b_nonnegative_for_gaussian_eta():
    """M_b = 1 + eta' - b*eta >= 0 for small Gaussian eta."""
    b = np.linspace(-4.0, 4.0, 4001)
    eta_fn = lambda b_arr: 0.1 * np.exp(-b_arr ** 2 / 2.0)
    admiss = admissibility_check_eta_b(eta_fn, b)
    assert admiss["M_b_min"] >= -1e-10, \
        f"M_b should be >= 0, got min={admiss['M_b_min']:.4f}"


def test_zero_eta_trivially_admissible():
    """eta=0 should pass all admissibility checks trivially."""
    b = np.linspace(-4.0, 4.0, 1001)
    eta_fn = lambda b_arr: np.zeros_like(b_arr)
    admiss = admissibility_check_eta_b(eta_fn, b)
    assert admiss["pass_mills"]
    assert admiss["pass_M_b"]
    assert admiss["M_b_min"] >= 0.99  # M_b = 1 everywhere
